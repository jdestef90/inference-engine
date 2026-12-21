# Gemma-4-12b cold-parity bisect (#110)

Part of spec #107. This note records the first-diverging-stage bisect for the
dense Gemma-4-12b runner using the #128 metadata audit, the #108
chunk-invariance gate and the #109 layer-diff harness, and what could be
settled without loading a model.

> Machine-quiet rule: no model was loaded, no `m1infer bench`/`serve` was run
> and no benchmark was executed for this note. Everything below is Tier-1
> (synthetic GGUFs and kernel tests) or a static comparison against
> `llama.cpp` at `88405c1af` (fetched read-only; no third-party source is
> vendored here). The real-model parity/bisect steps are listed as PENDING with
> their exact commands.

## State on entry

| run | cosine vs `llama-server` | gate | greedy |
| --- | --- | --- | --- |
| cold Q8_0 KV | 0.9904 | 0.999 | 3/32 |
| cold F16 KV | 0.9677 (issue text) / 0.999866 (recorded t50 re-run) | 0.9999 | - |

The per-layer accumulated cosine in #60 degraded from L25 onward. L25 is a
sliding-window layer (`sliding_window_pattern[25] = true`), so that is a
property of accumulation depth, not of a layer type.

## Named first-diverging stage

**Best-supported: the layer epilogue residual stream, i.e. the accumulating
`hidden`/`norm` activation kept in F16 at every post-attention and post-FFN
residual add.** It is not one kernel; it is the rounding of the residual at
each of the 48 layers.

Evidence already recorded in the repo (commit `eb8c0f2`, reverted by
`915c9ef`): keeping the residual stream F32 moved

- cold F16 cosine 0.999866 -> 0.999994 (gate 0.9999), and
- per-layer hidden cosine at L32/L36 0.9968 -> 0.9996,

while cold Q8_0 moved 0.9904 -> 0.9769. The late-layer per-layer numbers are
the signal: an error that is invisible early and grows with depth is an
accumulation effect, which is exactly what rounding the residual twice per
layer produces. The variant was reverted because it regressed Q8_0, and no
variant in that experiment improved F16 without regressing Q8_0.

Status: **PENDING real-model confirmation on current main** (see commands
below). This note does not claim the stage is confirmed; it is the leading
candidate and the only one with per-layer evidence.

## Stages ruled out (with evidence)

| Stage | Evidence | Verdict |
| --- | --- | --- |
| GGUF metadata scalars (eps, rope theta/dims, attention scale, softcap, embedding scale, norm placement, activation, SWA pattern, KV heads, top-k) | #128 audit: 1 mismatch in the tree, the Qwen GDN L2 eps; **no Gemma mismatch** | ruled out |
| Chunk-dependent prefill arithmetic | #108 fix; new real-geometry test (below) passes for F16 **and** Q8_0 KV at 200 tokens over a 128-token window and >1 KV page | ruled out |
| Proportional RoPE on global layers (`rope_freqs` divisor, `freq_dim` denominator, NeoX pairing) | new kernel test mirrors `ggml-metal/kernels/rope.metal`: `theta = pos * base^(-iw/n_dims) / freq_factor`, `x0/x1 = src[ic]/src[ic+n_dims/2]` | matches |
| GeGLU activation | `ggml-metal/kernels/unary.metal` `kernel_geglu` is the same tanh approximation (`0.7978845608*(x+0.044715x^3)`); m1infer matches | matches |
| V = K on global layers (V is the raw K projection, unweighted RMS norm, no RoPE) | `gemma4.cpp` graph: `Vcur = Kcur` is rebound before `Kcur = build_norm/rope`; m1infer copies K->V before norm/RoPE | matches |
| Q8_0 KV quantization rounding (`rint`+`clamp` vs ggml `roundf`, `127/amax` vs `1/(amax/127)`) | measured on 20k random 32-blocks: ~3.1e-6 of elements differ by one quantum, 0 differing scales. Across ~1e8 KV elements that is ~300 one-quantum differences | ruled out as the cause (too small); bit-exactness is still a nice-to-have |
| Paged attention geometry (d=256 SWA / d=512 global, 8/1 KV heads, padded uniform page stride, Q8_0 and F16) | existing `test_gemma4_attention` / `test_paged_attention` cases at these shapes vs a CPU reference | no structural error |

## Why the Q8_0 number is the hard one

The F16 run is already at the gate (0.999866 vs 0.9999). The Q8_0 run is
0.9904. The only configured difference between them is the KV type, and m1infer's
Q8_0 quantization is within one quantum of ggml's on ~3e-6 of elements. So the
Q8_0 gap is not explained by a quantization bug in m1infer; it is consistent
with the two sides having *different* Q8 KV noise (the oracle also quantizes,
with its own attention kernel specialization for quantized K/V) and the model's
attention being sensitive to it: Gemma uses `attn_scale = 1.0`, so scores are
much larger than a `1/sqrt(d)` model and the softmax is sharply peaked. A
synthetic measurement confirmed that sensitivity is a property of the model
family's scale, not of a specific shape (F16-vs-Q8_0 logits cosine collapses
even below the window on random weights), so it is not usable as a gate on
synthetic weights.

This means a Q8_0 cosine gate of 0.999 may be measuring the oracle's own
quantized-attention path rather than m1infer's error. That is a finding to
confirm on real weights, not a threshold to change.

## PENDING real-model steps (need a quiet machine and the oracle)

1. Per-layer bisect, m1infer side:

   ```bash
   M1INFER_STAGE_DUMP=hidden M1INFER_STAGE_DUMP_DIR=/tmp/dumps/m1 \
       build/src/cli/m1infer bench --model gemma-4-12b-it-UD-Q5_K_XL.gguf \
       --prompt "$PROMPT" --max-tokens 1
   ```

2. Per-layer bisect, oracle side: an instrumented `llama.cpp` build writing
   `layer_<L>.f32` = the input to layer L (`res->t_layer_inp[il]` in
   `gemma4.cpp`) into `/tmp/dumps/oracle`.

3. Name the stage:

   ```bash
   python3 scripts/layer_diff.py --oracle /tmp/dumps/oracle --m1 /tmp/dumps/m1 \
       --threshold 0.01
   ```

   Expected evidence: the first layer whose `incr_rel` crosses the threshold,
   and the peak incremental layer. If `incr_rel` is flat and small for every
   layer while `accum_rel` grows, the residual is accumulation (the epilogue
   precision finding); if one layer spikes, that layer's sub-stage is the bug.

4. Parity before/after (both KV types, greedy and cosine):

   ```bash
   python3 scripts/bench_suite.py --m1infer build/src/cli/m1infer \
       --models Gemma-4-12b --gates parity --quiet-check
   ```

5. Warm Prefix Turn parity (acceptance: unchanged or improved):

   the `parity/Gemma-4-12b warm-branched` gate in the same run.

## Tests added by this ticket

- `Gemma4 real-geometry chunk invariance: Q8_0 and F16 KV across the SWA
  window` (`tests/test_gemma4_runner.cpp`): 16 Q heads, 8 SWA / 1 global KV,
  head dims 256/512, 200 tokens over a 128-token window, chunk=1 vs
  chunk=2048 for both KV types.
- Gemma4 global proportional-RoPE case in `Core transformer ops ...`
  (`tests/test_dense_kernels.cpp`): `rope_freqs` factors over the full 512-wide
  head against the ggml formula.
