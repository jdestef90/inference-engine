# Qwen3.6-35B-A3B cold-parity close-out (#112)

Part of spec #107. This note closes out the Qwen3.6-35B-A3B (`qwen35moe`)
cold-parity residual using the method from #111 (MoE oracle attribution),
#128 (metadata audit), #108 (chunk invariance) and #109 (layer diff).

> Machine-quiet rule: no model was loaded, no `m1infer bench`/`serve` was run
> and no benchmark was executed for this note. Everything here is Tier-1
> (synthetic GGUFs and kernel tests), stdlib-Python harness tests, or a static
> reading of this tree and of `llama.cpp` at `88405c1af`. Real-model steps are
> **PENDING** with their exact commands.

## State on entry, and why the residual is stale

The parent spec carries `Qwen3.6-35B-A3B ~0.930` from an old run, with 32/32
greedy agreement. That number predates the fix recorded in this repository:

`0e290a4 fix(moe): renormalize Qwen3.6 router weights like llama.cpp
(Refs #51, #52)`

llama.cpp's `qwen35moe` graph builds the MoE FFN with `norm_w=true`, so the
selected top-k softmax weights are divided by their sum
(`src/models/qwen35moe.cpp` -> `build_moe_ffn`; `llama-graph.cpp:2550-2570` in
the #128 audit). Before the fix m1infer kept the raw softmax probabilities,
whose top-8 mass is only ~0.08-0.27 on this model, systematically
under-weighting the routed experts. The commit records, on real weights
against the `llama-server` oracle:

| model | KV | before | after | gate |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | F16 | 0.999418 | **0.999990** | 0.9999 |
| Qwen3.6-35B-A3B | Q8_0 | 0.999421 | **0.999990** | 0.999 |

32/32 greedy tokens and correct top-1 in both runs. Both gates pass on the
recorded run, so the ~0.930 residual is not the current state.

## Named component and attribution

**Routed-expert weighting: the top-k router probabilities must be
renormalized before they weight the expert outputs.** This is the only named
before/after stage diff for Qwen3.6 and it is what closed the gap.

Static re-check of the current tree (this ticket) confirms the fix is present
on every path, not just the one that was measured:

- host router (Mode B and prefill tail): `compute_router_topk(..., true)` in
  `src/core/qwen35moe_runner.cpp:610-613`;
- GPU router finalize (decode, #122): `renormalize=true` at
  `src/core/qwen35moe_runner.cpp:435`, implemented in `moe_router_finalize`
  (`shaders/50_moe_gemm.metal:39-77`) as
  `exp(l_k - max) / sum_{j<k} exp(l_j - max)`, which is algebraically the same
  as the host `p_k / sum_topk p` (the global softmax factor cancels);
- the shared expert is gated once by `sigmoid(ffn_gate_inp_shexp . x)` and the
  routed and shared outputs are each added to the residual once
  (`residual_adds`, `src/core/qwen35moe_runner.cpp:645-657`).

The #122 change is decode-only and leaves the cold-prefill logits the cosine
gate reads untouched. #108 (chunk-invariant prefill arithmetic) and #128 (GDN
L2 epsilon) landed after the recorded measurement and can only change the
number slightly; both were aimed at parity, so the F16 margin (0.999990 vs the
0.9999 gate) should be re-measured rather than assumed.

## Static audit of the MoE arithmetic (no defect found)

Reviewed against the ggml block layouts and the CPU reference in
`tests/test_moe_kernels.cpp`:

- decode gather-GEMV for every supported format (`moe_gemv_4rows_impl`),
  including IQ4_XS (Qwen3.6's expert format), Q4_K/Q5_K/Q6_K scale-min unpack,
  IQ3_S grid/sign indexing and mixed gate/down types;
- prefill tile loader (`moe_load_b_tile`) and MMA tile (`moe_mma_tile`) for the
  same formats;
- count/bin, indirect dispatch arguments, per-pair `h_out`/`y_out` indexing and
  the deterministic FP32 top-k reduction (`moe_reduce_tokens`);
- the down projection applies `topk_weight * down_scale` exactly once and the
  reduction sums over top-k (no double weighting).

No arithmetic mismatch was found. Two coverage gaps were closed with tests
(below): multi-`QK_K`-block prefill, and the decode wave-split miss path.

## Oracle sanitation (#111 method)

The suite's oracle is `llama-server --n-cpu-moe 999`: only the routed-expert
tensors run on the CPU; routing and the shared expert stay on Metal. It is a
mixed path, and its expert arithmetic differs from m1infer's gather-GEMM. A
residual this small cannot be assigned to m1infer from a single cosine; the
`scripts/moe_oracle_attribution.py` matrix is the tool for that (PENDING
below).

One concrete harness defect was found and fixed. `oracle_full_logprob_vector`
used to zero-fill token ids the oracle did not return. A log-probability of
`0.0` means probability `1`, so a truncated `n_probs=vocab` response made every
omitted token look certain and dominated the cosine norm. It now spreads the
remaining probability mass uniformly over the missing ids (maximum entropy),
and `oracle_logprob_coverage` is reported with the gate so truncation is
visible instead of silently distorting the score. With a complete response the
vector is unchanged, and **no gate threshold changed**.

## Tests added by this ticket

- `tests/test_moe_kernels.cpp`, `Prefill ...` case: multi-`QK_K`-block prefill
  (`d_model = d_ff = 512`, 2 blocks) for `Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS,
  IQ3_S`. The previous prefill cases used a single block, so the tile loader's
  `k0 >> 8` / `ib_sub` block indexing was untested.
- `tests/test_qwen35moe_runner.cpp`, `... decode miss wave-split agrees with
  the all-hit decode`: the same decode pass twice with a 16-slot cache (all
  hit) and a 12-slot cache (wave split), asserting the second pass is really
  all-hit / really missy and that the final top-1 and logit agree. Previously
  only the all-hit warm-collapse path was exercised; the split-wave weighting
  was not.
- `scripts/test_bench_suite.py`: truncated-response imputation preserves total
  probability mass, coverage is reported, empty/duplicate/out-of-range oracle
  entries are handled.

A related edge was observed and is **not** fixed here (kept out of #113's
shared MoE area): with an Expert Cache smaller than one wave's distinct misses
(e.g. 4 slots for top-8), `cache.insert` in the miss loop can evict an expert
already placed for the same wave, so its slot-table row points at another
expert. The real cache holds thousands of experts and the just-inserted rows
are probation-MRU, so this needs a cache smaller than `top_k` to trigger; the
12-slot case above shows the split is correct once the wave fits.

## PENDING real-model validation (quiet host)

`BUILD=build/src/cli/m1infer`, `ORACLE=~/llama-nightly/llama-server`,
`MODEL` from the bench-suite model directory, and the gate's counting prompt:

```bash
PROMPT="Count from one to one hundred, separating each number with a comma: 1, 2, 3,"
```

1. Cold parity, both KV types (this is the gate; expect cosine at or above the
   recorded 0.999990, 32/32 greedy and top-1 correct, and
   `oracle_coverage=1.0000` in the detail line):

   ```bash
   python3 scripts/bench_suite.py --m1infer "$BUILD" \
       --models Qwen3.6-35B-A3B --gates parity --quiet-check
   ```

2. Oracle attribution (CPU-MoE vs GPU-MoE vs m1 Metal; needs experts that fit
   on the GPU for the GPU leg, otherwise it is reported as a two-path run):

   ```bash
   python3 scripts/moe_oracle_attribution.py plan \
       --arch qwen35moe --model "$MODEL" --m1infer "$BUILD" \
       --oracle "$ORACLE" --vocab <vocab> --gpu-moe-ok --outdir /tmp/moe-attr/qwen35moe
   # run the printed oracle + m1 commands, then:
   python3 scripts/moe_oracle_attribution.py compare --dir /tmp/moe-attr/qwen35moe --json
   ```

3. If the cosine is below gate, localize the first diverging layer:

   ```bash
   M1INFER_STAGE_DUMP=hidden M1INFER_STAGE_DUMP_DIR=/tmp/dumps/m1 \
       "$BUILD" bench --model "$MODEL" --prompt "$PROMPT" --max-tokens 1
   python3 scripts/layer_diff.py --oracle /tmp/dumps/oracle --m1 /tmp/dumps/m1 \
       --threshold 0.01 --json
   ```

Expected evidence: a flat, small incremental error curve would confirm an
accumulation/oracle-path residual; a single spike names the layer and its
sub-stage.

4. Expert Cache hit rate and Memory Ledger reservation, before/after (this
   ticket changes no engine memory layout, so they should be identical):

   ```bash
   python3 scripts/bench_suite.py --m1infer "$BUILD" \
       --models Qwen3.6-35B-A3B --gates memory --quiet-check
   ```

## Files changed

- `tests/test_moe_kernels.cpp` (multi-block prefill coverage)
- `tests/test_qwen35moe_runner.cpp` (decode wave-split vs all-hit)
- `scripts/bench_suite.py` (oracle logprob imputation + coverage)
- `scripts/test_bench_suite.py` (tests for the above)
- this note
