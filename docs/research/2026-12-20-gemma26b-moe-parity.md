# Gemma-4-26B-A4B MoE parity close-out (#113)

Part of spec #107. This note carries Gemma-4-26B-A4B through the localization
method established by the MoE oracle sanitation ticket (#111), the metadata
audit (#128), the chunk-invariance work (#108) and the oracle layer diff
(#109), and records what could be settled without real weights.

> Machine-quiet rule: no model was loaded, no `m1infer bench`/`serve` and no
> benchmark was run for this ticket. Everything below is Tier-1 (synthetic
> MoE kernels and a synthetic Gemma4 MoE runner) or a static comparison against
> `llama.cpp` at `88405c1af` (read over the network; no third-party source is
> vendored here). The real-model steps are listed as **PENDING** with their
> exact commands.

## State on entry

| run | cosine vs `llama-server` | gate | greedy |
| --- | --- | --- | --- |
| cold Q8_0 KV | ~0.985 | 0.999 | 32/32 |
| cold F16 KV | ~0.983 | 0.9999 | - |

The numbers are from #48 / the #107 problem statement. Both KV types sit at the
same value, and F16 is not better than Q8_0 - unlike the dense Gemma-4-12b,
where F16 is far ahead. The greedy chain already agrees, so the residual is a
distribution-level difference, not a wrong answer.

Like the Qwen3.6 residual in #112, these numbers predate the parity fixes that
landed afterwards (#108 chunk invariance, #122/#123 decode work, #128 metadata,
proportional RoPE, softcap ordering), so they may be stale. They are
re-measured by the PENDING gate run below, not assumed.

## What the gate compares

`scripts/bench_suite.py` (`gate_parity`) compares the first-token logits of a
Cold Prefill (`m1infer bench --dump-logits`, log-softmaxed) with the oracle's
full-vocabulary logprobs, plus a 32-token greedy chain. The first-token vector
comes from the **prefill** path (default chunk 2048 tokens, i.e. the tiled GEMM
and tiled attention), not from decode.

## Method and evidence

### Metadata (#128): ruled out for Gemma

The scalar audit lists every value that enters the math for the 26B MoE:
layers/d_model, dense and expert FFN widths, expert count/top-k, per-layer KV
heads, 5:1 SWA pattern and window, head dims 512/256, rope theta and
`rope_freqs`, attention scale 1.0, RMS eps, final softcap 30, router input
scale, softmax + top-k renormalization, per-expert down scale, GeGLU, and
`sqrt(n_embd)` embedding scale. It found **no Gemma mismatch** (the only mismatch
in the tree was the Qwen GDN L2 epsilon, fixed there). KV type is a runtime
choice, not metadata.

### Graph order vs the reference (static)

`src/core/gemma4moe_runner.cpp` follows `src/models/gemma4.cpp` at `88405c1af`
layer for layer:

- attention: pre-norm, Q/K/V, per-head Q/K norm, unweighted V norm, RoPE,
  attention, output projection, post-attention sandwich norm, residual;
- shared branch: `ffn_norm -> gelu(gate) * up -> down -> post_ffw_norm_1`;
- routed branch: `pre_ffw_norm_2 -> router -> experts -> post_ffw_norm_2`;
- combine `shared + routed`, then `post_ffw_norm`, residual and
  `layer_output_scale`.

The fused `ffn_gate_up_exps` layout is also the reference's: `build_moe_ffn`
views the first `n_ff` rows as gate and the second `n_ff` as up, which is why
`ExpertLayerLayout::up_offset == gate_size / 2`. The GeGLU formula in
`moe_apply_act` and in the dense `geglu_op` is the same tanh approximation
`0.7978845608 * (x + 0.044715 x^3)` that `ggml-metal` uses.

### MoE/GeGLU arithmetic (Tier-1, synthetic)

- **Real geometry against an independent CPU reference.** A new case runs the
  fused gather-GEMM at `d_model=2816`, `expert_ff=704`, 128 experts, top-k 8,
  `IQ3_S` gate/up + `IQ4_NL` down (the 26B file's expert layout), for decode and
  a 37-token prefill, with GeGLU and the per-expert down scale. It matches
  `cblas_sgemv` per active expert.
- **Decode GEMV vs prefill gather-GEMM.** Repeating one token through the
  prefill path must give identical rows and agree with the decode GEMV. At the
  real geometry it does (max abs difference <= 1e-2, the F16 output quantum).
- **GeGLU accuracy.** With F32 weights and an F32 output, both paths match the
  CPU reference to < 1e-3 relative. The activation itself is not a source of
  percent-level error.

These tests say the expert gate/up/down math, the GeGLU activation, the fused
gate_up split and the down scale are correct at the 26B geometry. They do not
prove agreement with `llama.cpp` (a different reduction order and half
operands), but they rule out a gross MoE kernel defect.

### Chunk invariance (#108) in the MoE runner

`Gemma4MoeRunner::run_chunk` built its `ActivationChunk` without
`prefill_math`, so a multi-token prefill chunk of 2-8 tokens ran the small-M
GEMV and scalar-attention kernels while a larger chunk ran the tiled GEMM and
tiled attention. The same prompt therefore produced different logits depending
on how it was split - the exact class of bug #108 fixed for the dense runners -
and it hits Warm Prefix Turns, whose uncached suffix is often only a few tokens
(the parity branch suffix is three), while the cold comparison is one large
chunk.

**Fixed** in `src/core/gemma4moe_runner.cpp`: `prefill()` now marks its chunks
`prefill_math`, and the MoE runner forces the tiled GEMM/tiled attention path
for every multi-token chunk (`force_gemm` on the linear projections including
the fused QKV / shared-GeGLU dispatches, `force_tiled` on paged attention). A
single token stays on the decode GEMV path by design.

Before/after, synthetic Gemma4 MoE, 300-token prompt, logits vs the 300-token
chunk:

| chunk | before (cosine) | after (max abs diff) |
| --- | --- | --- |
| 128 / 64 / 16 | 1.0 | 0 |
| 8 | 0.978 | 0 |
| 4 | 0.978 | 0 |
| 2 | not measured | 0 |
| 1 | 0.978 | decode path, not compared |

The new assertion in `tests/test_gemma4moe_runner.cpp` requires bit-identical
logits for chunks 2, 4, 8, 16, 64 and 128 against 300.

### Expert Cache and Memory Ledger

The MoE runner's Mode A prefill sweep still leaves the Expert Cache empty
(asserted in the existing runner test), and the synthetic runner checks the
ledger returns to zero on unload. Real-model hit rate is PENDING below.

## Named component

**Fixed: chunk-dependent prefill arithmetic in the MoE runner.** Multi-token
chunks of 2-8 tokens used the small-M kernels; they now follow the same tiled
path as larger chunks, and the synthetic runner shows bit-identical logits
across chunk sizes 2..128 (section above). This is an m1infer bug independent of
any oracle, and it is in the Warm Prefix Turn path that the parity suite also
gates.

**Still open for the cold-parity residual: F16 activation/residual
accumulation, not the MoE expert arithmetic.** The MoE kernels, GeGLU and the
fused gate_up layout are correct against an independent reference at the real
geometry. Every activation, the residual stream and the expert-branch output
are F16 in this engine, so each of the 30 layers rounds twice per sublayer
before the next; the dense Gemma-4-12b bisect (#110) reached the same named
candidate independently, with recorded evidence that an F32 residual moves F16
cosine 0.999866 -> 0.999994. The F16-vs-Q8_0 symmetry here is consistent with
that: if activation rounding dominates, the KV type barely matters.

That is a candidate, not a confirmed attribution. The **oracle path** is the
other candidate: the bench suite's MoE oracle runs the routed experts on the
CPU (`--n-cpu-moe 999`), a different arithmetic path (#111). Both must be
separated on real weights before either is called the cause of the cold-parity
residual.

## PENDING real-model steps

Run on a quiet host with the real weights and the oracle. `MODEL` is
`gemma-4-26B-A4B-it-UD-IQ4_NL.gguf`, `BUILD=build/src/cli/m1infer`,
`ORACLE=~/llama-nightly/llama-server`, and the gate's counting prompt:

```bash
PROMPT="Count from one to one hundred, separating each number with a comma: 1, 2, 3,"
```

1. **Oracle attribution (#111 harness).**

   ```bash
   python3 scripts/moe_oracle_attribution.py plan \
       --arch gemma4 --model "$MODEL" --m1infer "$BUILD" --oracle "$ORACLE" \
       --vocab <vocab_size> --gpu-moe-ok --outdir /tmp/moe-attr/gemma26b
   # run the printed oracle-cpu-moe / oracle-gpu-moe / m1-metal commands
   python3 scripts/moe_oracle_attribution.py compare --dir /tmp/moe-attr/gemma26b --json
   ```

   Expected evidence: pairwise `O=cos(cpu,gpu)`, `Mc=cos(m1,cpu)`,
   `Mg=cos(m1,gpu)` and a verdict. `--gpu-moe-ok` only if enough experts fit on
   the GPU; otherwise it is a two-path run and must be reported as such. A
   small `O` with `Mg > Mc` means the CPU-MoE oracle is the outlier.

2. **Parity gate, both KV types, before/after.**

   ```bash
   python3 scripts/bench_suite.py --m1infer "$BUILD" --models Gemma-4-26B-A4B \
       --gates parity --quiet-check --out /tmp/gemma26b-parity.json
   ```

   Acceptance: Q8_0 >= 0.999, F16 >= 0.9999, 32/32 greedy, correct top-1 - or a
   documented oracle-noise argument with this evidence attached. No threshold
   is changed.

3. **Per-layer localization (if the verdict is `engine-bug`).**

   ```bash
   M1INFER_STAGE_DUMP=hidden,router,ffn_out M1INFER_STAGE_DUMP_DIR=/tmp/dumps/m1 \
       "$BUILD" bench --model "$MODEL" --prompt "$PROMPT" --max-tokens 1
   python3 scripts/layer_diff.py --oracle /tmp/dumps/oracle --m1 /tmp/dumps/m1 --json \
       > /tmp/moe-attr/gemma26b/m1-metal.layer.json
   python3 scripts/moe_oracle_attribution.py compare --dir /tmp/moe-attr/gemma26b
   ```

   The oracle directory needs an instrumented `llama.cpp` build writing
   `layer_<L>.f32` (input to layer L). Expected evidence: the first layer whose
   `incr_rel` crosses the threshold and the peak incremental layer - the
   before/after stage diff this ticket still owes. If `incr_rel` stays flat
   while `accum_rel` grows, it is accumulation (the F16 candidate); a spike
   names that layer's sub-stage.

4. **Expert Cache hit rate and Memory Ledger** (must be unchanged within
   noise): the `bench` hit-rate and ledger lines from the same run, over a
   warm 256-token decode (`MOE_WARM_DECODE_TOKENS` in `scripts/bench_suite.py`),
   plus the zero-swap/footprint fields of `/tmp/gemma26b-parity.json`.

## What changed in this ticket

- `src/core/gemma4moe_runner.cpp` (+ header): prefill chunks carry
  `prefill_math`, and multi-token chunks force the tiled GEMM/tiled attention
  path, so prefill arithmetic no longer depends on chunk size. Single-token
  decode is unchanged.
- `tests/test_moe_kernels.cpp`: real 26B geometry case (IQ3_S gate_up +
  IQ4_NL down, 128 experts, top-k 8, d_model 2816, expert_ff 704, GeGLU);
  decode-GEMV vs prefill-gather-GEMM cross-check; tight F32 GeGLU reference
  check. The case harness gained optional `identical_rows`, `out_f32`,
  `ref_f32` and `out_f16` knobs for them.
- `tests/test_dense_kernels.cpp`: same-input multi-projection GEMV vs separate
  projections (the previously untested `encode_linear_multi` fusion used by the
  MoE runner's QKV and shared GeGLU branch).
- `tests/test_gemma4moe_runner.cpp`: bit-identical prefill across chunk sizes
  2/4/8/16/64/128 vs 300.
- No release-gate threshold changed. No model loaded.
