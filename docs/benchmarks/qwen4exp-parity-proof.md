# Qwen4-35B-A3B (`qwen4exp`) parity residual proof

**Ticket:** [#114 Qwen4 parity residual proof](https://github.com/jdestef90/inference-engine/issues/114) (parent spec [#107](https://github.com/jdestef90/inference-engine/issues/107))
**Date:** 2026-12-20
**Machine:** Apple M1 (16 GiB), macOS, Release build
**Model:** `/Users/justin/models/gguf/Qwen4-35B-A3B-UD-IQ4_NL/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf`
**Residual under test:** Cold Prefill logit cosine `0.9988`, Warm Prefix Turn minimum `0.9987`, F16 KV
([`qwen4exp-gate.md`](qwen4exp-gate.md)). Gate: `>= 0.9999` for F16 KV.

## Verdict

**MEASURED on the real model (2026-12-21): the residual is precision-driven
(F16 storage plus accumulation order), amplified by discrete MoE routing, not a
single structural layer defect.** The per-layer curve against the CPU oracle is
not perfectly flat: every layer sits at a baseline `incr_rel` of `~1.5e-3` (the
F16 storage floor), and a few layers add token-specific excursions. The
excursions belong to one token row at a time, not to a layer, which is the
signature of a near-tied router flipping an expert after a tiny upstream
difference - not of a wrong kernel, which would raise every token in that
layer.

- Full 8-token cold chunk: first `incr_rel > 0.01` at **L29**, peak at **L34**
  (`0.0487`). The whole L29+ regime is carried by token position 2: per token,
  pos2 rises from `~1.5e-3` to `0.032` at L29 and peaks `0.166` at L34, while
  the other seven tokens stay near the floor (decomposition below).
- The gated last token (pos7, whose logits are the Cold Prefill gate): nothing
  above `0.01` until **L36** (`0.0117`, also the peak), final `accum_cos`
  `0.999985`, `accum_rel` `0.0054` - a smooth curve with one marginal
  excursion.
- The pos2 event is deterministic arithmetic, not a chunk artifact: an
  independent one-token-at-a-time (step) run reproduces it exactly (L29
  `0.0321`, L34 `0.1659`).
- Logits: Cold Prefill for this 8-token prompt cosine `0.999996`, top-1 match;
  Warm Prefix step minimum `0.9968` (pos4), top-1 match at every step.

What the evidence rules in or out:

- **Ruled out as the sole cause:** a one-layer structural mismatch. No layer is
  wrong for all tokens; the largest excursions are single-token and cascade
  forward. The pre-#88 structural mismatch was cosine `0.361`, not `0.9988`.
- **Supported as the dominant mechanism:** F16 storage and accumulation order.
  The Metal path rounds the residual stream and most intermediates to F16 with
  tiled FP32 accumulation; the CPU tracer keeps F32 with `double`
  accumulation. The measured floor (`~1.5e-3` per layer) matches the F16 unit
  roundoff.
- **Excluded by the router bisect (2026-12-22):** a data-dependent per-expert
  defect. Router logits are now dumped on both sides and the pos2 flips are
  near-ties (margins `8e-5`-`2e-4` nats) flipped by F16-scale logit
  differences; see [Router bisect](#router-bisect-measured-2026-12-22). The
  residual is precision-driven, not a wrong expert.

No gate threshold was changed, and no other family's code or gate was touched.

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

## Real-model evidence (measured 2026-12-21)

Measured on the real two-shard model on a quiet M1 host: the full 8-token cold
chunk from the commands below, nothing reduced. Prompt: the first 8 ids of "The
quick brown fox jumps over the lazy dog."
(`760 3841 13477 37550 33075 888 279 15217`), F16 KV on both sides (the Metal
runner's default, `Q4EXP_KV_F16=1` on the CPU oracle). `block_count=41`
includes one non-executable nextn block, so 40 trunk layers are dumped. Wall
times: Metal cold `4.82 s`, CPU oracle cold `33.40 s`, Metal step `4.30 s`, CPU
oracle step `38.67 s`. Raw dumps, logs and analyses are preserved outside the
repo under `results/114/`.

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

   Measured: `first diverging layer: L29`, `peak incremental error: L34`
   (`incr_rel 0.0487`). `accum_cos` stays `1.000000` through L28 (6 decimals)
   and ends `0.999931`; `accum_rel` ends `0.0118`.

   `incr_rel` per layer, full 8-token cold chunk (the metric the threshold
   applies to):

   | pair | pair |
   |---|---|
   | L0 -- | L1 0.000946 |
   | L2 0.000913 | L3 0.001212 |
   | L4 0.000719 | L5 0.001173 |
   | L6 0.001079 | L7 0.002723 |
   | L8 0.002898 | L9 0.001980 |
   | L10 0.000921 | L11 0.000620 |
   | L12 0.001437 | L13 0.002021 |
   | L14 0.001195 | L15 0.001525 |
   | L16 0.003310 | L17 0.001944 |
   | L18 0.001489 | L19 0.001372 |
   | L20 0.003233 | L21 0.001934 |
   | L22 0.000831 | L23 0.001644 |
   | L24 0.001707 | L25 0.001142 |
   | L26 0.001316 | L27 0.001495 |
   | L28 0.002136 | L29 0.012269 |
   | L30 0.020680 | L31 0.011622 |
   | L32 0.013287 | L33 0.003566 |
   | L34 0.048730 | L35 0.015170 |
   | L36 0.014628 | L37 0.015243 |
   | L38 0.034666 | L39 0.010455 |

   **Per-token decomposition.** The dump is `[tokens, hc*d_model]` and the model
   is causal, so each token row is independent. The L29 regime is one token:

   | token | median incr_rel L1-28 | median incr_rel L29-39 | max incr_rel (layer) | accum_rel at L39 |
   |---|---|---|---|---|
   | pos0 | 0.00153 | 0.00208 | 0.00935 (L17) | 0.00096 |
   | pos1 | 0.00130 | 0.00225 | 0.00504 (L27) | 0.00104 |
   | pos2 | 0.00152 | 0.04089 | 0.16593 (L34) | 0.03211 |
   | pos3 | 0.00159 | 0.00731 | 0.03258 (L38) | 0.00959 |
   | pos4 | 0.00171 | 0.00405 | 0.00825 (L36) | 0.00343 |
   | pos5 | 0.00152 | 0.00482 | 0.08805 (L38) | 0.01714 |
   | pos6 | 0.00158 | 0.00357 | 0.00662 (L36) | 0.00372 |
   | pos7 | 0.00162 | 0.00295 | 0.01172 (L36) | 0.00540 |

   The pos2 event reproduces in the independent step run (`first diverging
   L29`, peak L34 `0.165856`). The step curve of the gated token pos7 is
   `first diverging L17` (`0.0102`), peak L38 (`0.0471`), `accum_cos 0.999765`:
   the warm path carries more KV and summation-order error, which is why the
   Warm Prefix minimum is lower than Cold Prefill.

   **Logits** from the saved binaries: cold `0.999996` (top-1 match); step per
   position `1.000000 1.000000 0.999752 0.999956 0.996797 0.998596 0.998863
   0.999861`, top-1 match at every step.

4. **The confirming experiment (done, 2026-12-22):** both runners now dump
   `router` / `router_ids` / `router_weights`, and `scripts/router_diff.py`
   compares them. The pos2 L29-L34 window is a confirmed near-tied routing
   flip: see [Router bisect](#router-bisect-measured-2026-12-22). A
   data-dependent per-expert defect is excluded.

5. **Higher-precision experiment:** keep a master copy of the
   Hyper-Connection streams in F32 and round only at the sublayer boundary,
   then re-run the same curve and the gate. This is the direct test of the
   precision hypothesis and the way to close the remaining step-path gap. It is a
   kernel change behind a flag and must be re-validated on the real model; it
   is not attempted here because it touches the Qwen4 runner/SSM files that
   #125 is editing in parallel.

## Router bisect (measured 2026-12-22)

Same model, prompt, 8-token cold chunk and F16 KV as the curve above. Both
runners dumped the router decision (`M1INFER_STAGE_DUMP=router,router_ids,
router_weights`): `router` is the `[n_experts]` logits row, `router_ids` the
selected experts and `router_weights` their renormalized weights, one row per
token tagged `chunk1_pos<P>_L<L>`. `scripts/router_diff.py` compares the two
directories. That is 320 rows (8 positions x 40 layers), `top_k` 8 of 256
experts.

Margin is the selection margin in nats (logit units): the 8th selected logit
minus the first rejected. `max|dlogit|` is the largest per-expert logit
difference between Metal and the CPU oracle on that row.

| pos2 | metal margin | cpu margin | max\|dlogit\| | expert set |
|---|---|---|---|---|
| L28 | 0.048581 | 0.049257 | 0.001888 | same |
| L29 | 0.000232 | 0.000196 | 0.001493 | **differs** (96 vs 126) |
| L30 | 0.045301 | 0.062905 | 0.086702 | same |
| L31 | 0.085192 | 0.112676 | 0.057562 | same |
| L32 | 0.073523 | 0.083893 | 0.052136 | same |
| L33 | 0.008169 | 0.026754 | 0.032494 | same |
| L34 | 0.000083 | 0.001244 | 0.035873 | **differs** (48 vs 154) |
| L35 | 0.060077 | 0.065202 | 0.064483 | same |

Three of the 320 rows select a different set: pos2 L29 (Metal 96, oracle 126),
pos2 L34 (Metal 48, oracle 154) and pos5 L38 (Metal 208, oracle 2). Every one
is a near-tie: the boundary margin is `6.5e-5`-`2.3e-4` nats, one to two
orders of magnitude below the logit difference on the same row
(`1.5e-3`-`3.6e-2`). The logits are around `-4`, so those differences are
`~4e-4` to `~1e-2` relative: the F16 unit roundoff `u = 4.9e-4` is exactly the
scale. The largest single-row delta (pos2 L36, `0.188`) is downstream of the
L34 flip, not an independent router error. At L34 the order of experts 150
and 214 also swaps without changing the selected set; the set difference is
only at the boundary.

**Tie-break comparison with llama.cpp.** At `88405c1af`,
`src/models/qwen4exp.cpp` calls `build_moe_ffn` with
`LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX` and `norm_w = true`. Selection is
`ggml_argsort_top_k(softmax(logits), n_expert_used)`, a full descending
argsort with `std::sort` and a value-only comparator, so on exact ties the
order is unspecified. m1infer's `compute_router_topk` selects descending with
a lower-id tie-break and renormalizes the selected weights. Softmax is
monotone, so selection and the normalized weights agree in exact arithmetic.
No measured flip has equal boundary logits, so no tie-break rule would change
them; there is no production semantic change to make here.

**Verdict: irreducible at F16.** The flips are inherent to the F16 residual /
activation path feeding the router, not a wrong expert or a tie-break rule.
Closing the remaining gap needs higher precision on that path (the F32
master-stream experiment in item 5), which is a separate decision. This pass
added dump-gated diagnostics only; no computation changed, and the cold and
step logits are bitwise identical to the saved #114 runs.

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

Router bisect (2026-12-22):

- `src/core/stage_profiler.{hpp,cpp}`: `dump_router` for the `router`,
  `router_ids` and `router_weights` stages.
- `src/core/qwen4exp_metal_runner.cpp`, `src/core/qwen4exp_ssm.cpp`: router
  dumps on the full-attention and SSM MoE paths.
- `src/core/qwen4exp_runner.cpp`: router dumps in the CPU oracle.
- `scripts/router_diff.py`, `scripts/test_router_diff.py`: margin and expert-set
  diff tool plus its unit tests.
