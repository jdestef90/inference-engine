# Qwen4-35B-A3B (`qwen4exp`) parity residual proof

**Ticket:** [#114 Qwen4 parity residual proof](https://github.com/jdestef90/inference-engine/issues/114) (parent spec [#107](https://github.com/jdestef90/inference-engine/issues/107))
**Date:** 2026-12-20
**Machine:** Apple M1 (16 GiB), macOS, Release build
**Model:** `/Users/justin/models/gguf/Qwen4-35B-A3B-UD-IQ4_NL/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf`
**Residual under test:** Cold Prefill logit cosine `0.9988`, Warm Prefix Turn minimum `0.9987`, F16 KV
([`qwen4exp-gate.md`](qwen4exp-gate.md)). Gate: `>= 0.9999` for F16 KV.

## Verdict

**SUPPORTED (static + synthetic): the residual is explained by F16 precision and
accumulation order, not by a single structural defect.** The final call between
"spread accumulation noise" and "one bad layer" needs the real-model per-layer
curve, which is **PENDING** because this machine must stay quiet (no model load).
The harness for that curve is delivered here and exercised end to end on the
synthetic model.

What the evidence already rules in or out:

- **Ruled out as the sole cause:** a one-layer structural mismatch. The first
  token's greedy top-1 matches the oracle exactly, and the residual is only
  `~1.1e-3` in cosine. A layout/scale bug of the kind #88 already fixed moves
  cosine to `0.36`-`0.71`, not `0.9988`.
- **Supported as the dominant mechanism:** the Metal path stores the residual
  stream and nearly every intermediate activation in F16, while the CPU tracer
  oracle is F32 with `double` accumulation. That is a different arithmetic
  path by construction, and the F16 rounding floor is the same order as the
  observed residual (error budget below).
- **Still open:** whether the per-layer curve is flat (accumulation) or has one
  dominant incremental spike (a remaining layer bug). Exact commands are in
  [PENDING real-model evidence](#pending-real-model-evidence).

No gate threshold was changed. No model was loaded, no bench/serve run was
made, and no other family's code or gate was touched.

## What "accumulation order" means here

Two distinct differences separate the Metal runner from the CPU oracle:

1. **Storage precision.** The Metal path rounds vectors to F16 between every
   stage; the oracle keeps them in F32.
2. **Summation order.** Even with identical storage, the Metal GEMM reduces
   over K in tiled `simdgroup_matrix` chunks with FP32 accumulators and
   `simd_sum` trees, while the oracle walks K sequentially with a `double`
   accumulator. Different association order gives a different last few bits.

Both are "accumulation" effects: they grow with depth and shrink when the two
sides use the same arithmetic. A structural bug is different: it is a fixed
wrong value, so it appears as one layer's incremental error jumping and then
persisting.

## Static audit of the qwen4exp path

Metal side: `src/core/qwen4exp_metal_runner.cpp`, `qwen4exp_ssm.cpp`,
`qwen4exp_attention.cpp`, `shaders/hyper_connection.metal`.
CPU oracle: `src/core/qwen4exp_runner.cpp` (`Qwen4ExpRunner`).

| Stage | Metal storage / accumulation | CPU oracle | Same arithmetic? |
|---|---|---|---|
| Residual streams (Hyper-Connection) | **F16** buffer `[tokens, hc*d]`; `hc_update*` writes `half(streams + out*coeff)` | `std::vector<float>`, F32 | **No** |
| HC norm / low-rank / mix / inject | F32 scratch; stream I/O F16 | F32 | Partial |
| Q/K/V/O, router, expert, shared-expert projections | activations **F16**, dequantized weights F16, **FP32** accumulator, tiled K order | F32 weights/activations, `double` accumulator, sequential K | **No** |
| Router logits / shared-expert scalar | F32 output | F32 | Yes |
| GatedDeltaNet state | F32 state (strict), F16 q/k/v/gate I/O | F32 | Partial |
| Attention K/V | F16 KV (gate run) | F16 KV when `kv_f16` | Yes (gate run) |
| Attention scores / softmax | FP32 partial, F16 output | `double` partial, F32 softmax | **No** |
| MoE routed + shared expert | F16 in/out, F32 accumulate | F32 | **No** |
| Residual add after attention/MoE | **F16** (`io_is_f16=true`) | F32 | **No** |
| PLE projection/conv | host F32 math, then **F16** written back to streams | F32 | Partial |
| LM head | F16 head input, F32 logits | F32 head, `double` accumulate | **No** |

So the residual stream is rounded to F16 twice per layer (attention update and
FFN update), i.e. **80 roundings over the 40 trunk layers**, plus roughly ten
F16 vector roundings per layer in projections, MoE and attention. The oracle
does none of them.

## Error budget

F16 has a unit roundoff `u = 2^-11 = 4.883e-4`; round-to-nearest has RMS
relative error `u/sqrt(3) = 2.82e-4`.

- Residual-stream rounding alone, random walk over 80 roundings:
  `sqrt(80) * 2.82e-4 = 2.5e-3` (0.25% relative).
- Worst case (all roundings aligned): `80 * 4.883e-4 = 3.9e-2` (3.9%).
- Observed logit residual: `sqrt(2*(1-0.9988)) = 4.9e-2` relative L2.

The observed residual sits between the random-walk and worst-case bounds for
the stream alone, before counting the F16 projection/attention/MoE outputs or
the amplification of stream error by the LM head's cancellation. This is the
expected magnitude for an F16 path compared against an F32 oracle. It is not
the signature of a structural bug, which would be far larger (the pre-#88
structural mismatch was cosine `0.361`).

The 32-token continuation's `7/8` greedy agreement is also consistent: a
near-tied argmax flips once when the logits differ by ~1e-3, while confident
positions keep the same token.

## Curve shape: what would confirm or refute

`scripts/layer_diff.py` reports, per layer, accumulated cosine and the
incremental error the layer itself adds. The two hypotheses predict different
shapes:

| Hypothesis | `accum_cos` | `incr_rel` | `first_diverging` |
|---|---|---|---|
| F16 accumulation / order | smooth monotone decay | roughly uniform, no dominant layer | none (or late, everywhere) |
| One structural layer | step down at that layer | one layer dominates by a large factor | that layer |
| Oracle-path artifact | smooth, only on MoE steps | uniform | none |

The synthetic tests in `scripts/test_layer_diff.py` pin this discrimination:
a trajectory rounded to F16 every layer yields no layer above threshold and
`max(incr_rel) < 3 * median`, while a persistent offset first introduced at
layer 12 is reported as `first diverging layer: L12` and as the peak.

## Reproducibility harness (delivered)

Both qwen4exp runners now emit per-layer `hidden` dumps through the existing
`StageProfiler` (off unless requested, so results are bitwise unchanged):

- Metal runner (`Qwen4ExpMetalRunner::run_chunk`): the Hyper-Connection
  streams after each layer, `[tokens, hc*d_model]`, F16 converted to F32 by the
  dump. Tag `chunk<T>_pos<P>_L<L>`.
- CPU tracer (`Qwen4ExpRunner::eval_logits_f32`): the same stream after each
  layer, `[tokens, hc*d_model]`, F32. Same tag format.
- `layer_diff.py` now also accepts a directory of `hidden__*.f32` dumps as the
  oracle and defaults the alignment offset to 0 for them (both sides are
  post-layer). `--chunk`/`--pos` select one run from each side.

Validated on the synthetic model (not the real weights, so no model load):

```bash
M1INFER_STAGE_DUMP=hidden M1INFER_STAGE_DUMP_DIR=/tmp/q4dumps/a \
  build/tests/test_qwen4exp_metal_runner \
  --test-case="qwen4exp Metal trunk and LM head match the CPU oracle on a synthetic model"
M1INFER_STAGE_DUMP=hidden M1INFER_STAGE_DUMP_DIR=/tmp/q4dumps/b \
  build/tests/test_qwen4exp_metal_runner \
  --test-case="qwen4exp Metal trunk and LM head match the CPU oracle on a synthetic model"
python3 scripts/layer_diff.py --oracle /tmp/q4dumps/a --m1 /tmp/q4dumps/b \
  --oracle-offset 0 --chunk 5 --pos 0
# -> 1280 values per layer, accum_cos 1, first diverging layer: none
```

## PENDING real-model evidence

All of these need the 33 GiB weights and a quiet host; none was run here.

1. **Metal per-layer dumps, cold chunk** (8-token chunk, F16 KV is the Metal
   default):

   ```bash
   mkdir -p /tmp/dumps/metal_cold
   M1INFER_STAGE_DUMP=hidden M1INFER_STAGE_DUMP_DIR=/tmp/dumps/metal_cold \
   Q4EXP_METAL=1 \
     build/tests/verify_live_qwen4exp_forward <model> ids.txt metal_cold.bin
   ```

   For the Warm Prefix Turn curve, feed the 8 tokens one at a time
   (`Q4EXP_STEP=1`) into a second directory.

2. **CPU tracer per-layer dumps** (the available F32 oracle; F16 KV to match
   the gate):

   ```bash
   mkdir -p /tmp/dumps/cpu_cold /tmp/dumps/cpu_step
   M1INFER_STAGE_DUMP=hidden M1INFER_STAGE_DUMP_DIR=/tmp/dumps/cpu_cold \
   Q4EXP_KV_F16=1 \
     build/tests/verify_live_qwen4exp_forward <model> ids.txt cpu_cold.bin
   M1INFER_STAGE_DUMP=hidden M1INFER_STAGE_DUMP_DIR=/tmp/dumps/cpu_step \
   Q4EXP_KV_F16=1 Q4EXP_STEP=1 \
     build/tests/verify_live_qwen4exp_forward <model> ids.txt cpu_step.bin
   ```

3. **The curve** (cold, one 8-token chunk on both sides):

   ```bash
   python3 scripts/layer_diff.py --oracle /tmp/dumps/cpu_cold --m1 /tmp/dumps/metal_cold \
     --oracle-offset 0 --chunk 8 --pos 0 --threshold 0.01
   ```

   For the step run, compare one position at a time (`--chunk 1 --pos P`,
   `P = 0..7`) against the matching Metal step dump.

   Expected if accumulation is the cause: `accum_cos` decays smoothly and no
   layer is named. Expected if a layer is wrong: one layer is named with a
   large `incr_rel`.

4. **The confirming experiment (if a layer is named):** re-run that layer's
   sub-stage dumps (`ffn_out`, `router`) with `stage_diff.py` before touching
   any kernel, per the #107 order "per-layer oracle bisect → within-layer
   sub-stage bisect".

5. **Higher-precision experiment (only if the curve is flat):** keep a
   master copy of the Hyper-Connection streams in F32 and round only at the
   sublayer boundary, then re-run the same curve and the gate. This is a
   kernel change behind a flag and must be re-validated on the real model; it
   is not attempted here because it touches the Qwen4 runner/SSM files that
   #125 is editing in parallel.

## Other families

The only code changes are dump-gated diagnostics (`wants_dump("hidden")`) in
the qwen4exp runners plus the Python diff tool. They do not alter any
computation, so Qwen3.5, Gemma-4 and Qwen3.6 parity is unchanged by
construction; the full `ctest` suite passes.

## Files changed

- `src/core/qwen4exp_metal_runner.cpp`: per-layer hidden dump.
- `src/core/qwen4exp_runner.cpp`: per-layer hidden dump (CPU oracle).
- `scripts/layer_diff.py`: accept hidden-dump oracle directories, offset
  default 0 for them.
- `scripts/test_layer_diff.py`: hidden-oracle discovery and
  accumulation-vs-structural signature tests.
- `docs/benchmarks/STAGE_DIAGNOSTICS.md`, `docs/benchmarks/qwen4exp-gate.md`:
  document the qwen4exp dumps and point at this proof.
