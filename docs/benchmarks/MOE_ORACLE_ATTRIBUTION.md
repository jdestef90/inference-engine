# MoE oracle sanitation and attribution (#111)

Part of spec #107. This note is the deliverable for #111: a method that
separates an oracle-path artifact from a real m1infer error on the MoE parity
residuals, the code analysis behind it, and the exact commands for the
real-model validation phase.

Reference for the llama.cpp side: `ggml-org/llama.cpp` at commit `88405c1af`,
the same commit used by the #128 metadata audit. It was read over the network;
no third-party source is vendored here. m1infer values are cited from this
tree.

> Machine-quiet rule: no model was loaded, no `m1infer bench`/`serve` and no
> benchmark were run for this ticket. Everything below that needs real weights
> is marked **PENDING** with the command that will produce it. The harness and
> its classification logic are covered by stdlib unit tests.

## The residuals

The parity gate (`scripts/bench_suite.py`, `gate_parity`) compares m1infer with
`llama-server` on the same prompt. It requires greedy top-1 agreement, a
32-token exact greedy chain, and

```
cos(logsoftmax(m1infer_logits), oracle_logprobs) >= 0.999   (Q8_0 KV)
                                                   >= 0.9999 (--kv-f16)
```

Measured residuals on the MoE models: **~0.930** for Qwen3.6-35B-A3B and
**~0.985** for Gemma-4-26B-A4B (#48). Qwen4-35B-A3B is ~0.9988 (#88) but its
Metal runner has a separate CPU tracer.

A cosine this far below the gate is not a rounding story on its own. The
question this ticket answers is *where the difference enters*: in the experts,
in the routing, or in the oracle's arithmetic path.

## The arithmetic paths

| Path | Who computes the routed experts | Weights / accumulation | How it is selected |
| --- | --- | --- | --- |
| `oracle-cpu-moe` | llama.cpp **CPU** backend | ggml CPU quant dot products, CPU SIMD reduction order | `llama-server -ngl 99 --n-cpu-moe 999` |
| `oracle-gpu-moe` | llama.cpp **Metal** backend | ggml-metal `mul_mat_id` kernels | `llama-server -ngl 99` (no override) |
| `m1-metal` | m1infer gather-GEMM | m1infer's own kernels, half operands / FP32 accumulation | `m1infer bench` |
| `m1-cpu-tracer` | m1infer CPU runner | m1infer reference arithmetic on the CPU | `m1infer bench --cpu-oracle` (**qwen4exp only**) |

### What `--n-cpu-moe 999` actually moves

llama.cpp's `-ncmoe/--n-cpu-moe N` is a tensor-buffer override, not a whole-layer
offload (`common/arg.cpp:2753-2762`):

```
llm_add_n_cpu_ffn_overrides(value, LLM_FFN_EXPS_REGEX, params.tensor_buft_overrides);
```

with the routed-expert regex `\.ffn_(up|down|gate|gate_up)_(ch|)exps`
(`common/common.h:1300`) and the CPU buffer type (`common/common.h:1308-1319`).
`N = 999` exceeds every layer count, so every routed-expert tensor is placed in
CPU memory.

Two consequences matter for attribution:

- The **router** (`ffn_gate_inp`) and the **shared expert** (`ffn_*_shexp`) do
  not match that regex, so they stay on the GPU. The CPU-MoE oracle is a
  *mixed* path: GPU attention, GPU routing, CPU routed experts, GPU shared
  expert. It is not a pure CPU reference.
- Only the expert `mul_mat_id` is dispatched to the CPU backend. Its arithmetic
  (quantized dot product, K-reduction order, FP32 accumulator grouping) is
  different from both m1infer's gather-GEMM and llama.cpp's own Metal
  `mul_mat_id`.

The bench suite uses exactly this configuration for every MoE oracle
(`scripts/bench_suite.py:1073-1124`, the `--n-cpu-moe 999` at `:1090-1091`).
So the Qwen3.6 and Gemma-4 residuals were measured against a CPU-expert
oracle by construction.

### m1infer's side

- Router: softmax over all experts, top-k, optional renormalization
  (`compute_router_topk`, `src/core/expert_streamed.cpp:269-311`). Qwen3.6 and
  Gemma-4 both renormalize (`src/core/qwen35moe_runner.cpp:564-575`,
  `src/core/gemma4moe_runner.cpp:581-592`); Gemma also applies
  `ffn_gate_inp.scale` and `1/sqrt(d_model)` before softmax.
- Expert FFN: fused gather-GEMM over Expert Cache / Prefill Staging Ring slots
  (`src/metal/moe_kernels.mm`, `shaders/50_moe_gemm.metal`). Decode is a GEMV
  with a fused weighted top-k reduction; prefill bins pairs by expert, runs an
  indirect tiled GEMM and a deterministic FP32 weighted reduction. Mixed
  gate/down quant types and the per-expert down scale are applied there
  (`src/core/qwen35moe_runner.cpp:590-603`,
  `src/core/gemma4moe_runner.cpp:607-622`).

### The CPU-tracer leg

m1infer has a CPU tracer for **qwen4exp only**: `m1infer bench --cpu-oracle`
selects `Qwen4ExpRunner` instead of the Metal Expert-Streamed runner
(`src/cli/main.cpp:572-580`, `:707`). There is **no** CPU tracer for
`qwen35moe` or `gemma4moe`; the harness reports that leg as unavailable rather
than pretending otherwise. Closing that gap would be a separate change.

## Why a MoE residual is hard to attribute

1. **Discrete routing amplification.** A tiny numeric difference in the router
   logits can flip one expert in the top-k. The output then changes by a whole
   expert contribution, not by a rounding error. A cosine can drop sharply even
   when every individual kernel is within tolerance.
2. **Different reduction orders.** CPU ggml, ggml-metal and m1infer sum the same
   K dimension in different groupings; MoE FFNs have narrow expert widths
   (512 / 704), where the effect is relatively larger than in a dense 15k FFN.
3. **Mixed oracle path.** Because routing and the shared expert stay on GPU,
   the CPU-MoE oracle can disagree with the GPU-MoE oracle for reasons that
   have nothing to do with m1infer.
4. **Chain compounding.** The 32-token exact-match criterion compares a greedy
   chain. One near-tie early makes the rest of the chain meaningless. The
   first-token full-vocabulary cosine is the more stable signal, and the
   branch-tip top-1 margin says whether a chain divergence was a coin flip.

Therefore: *never* call a MoE residual an engine bug from a single cosine.
Compare the paths against each other first.

## Attribution criteria

The harness implements these in `scripts/moe_oracle_attribution.py`
(`classify`). `O = cos(cpu, gpu)`, `Mc = cos(m1, cpu)`, `Mg = cos(m1, gpu)`,
`best = max(Mc, Mg)`, `worst = min(Mc, Mg)`.

| Verdict | Condition | Meaning / action |
| --- | --- | --- |
| `pass` | `worst >= engine_gate` | m1 matches both oracle paths; nothing to attribute. |
| `engine-bug` | `O >= oracle_agreement` and `best < engine_gate` | The two oracle paths agree, m1 matches neither. Real engine difference; localize with `layer_diff.py` and name the stage. |
| `engine-bug` | `O < oracle_agreement`, `best < engine_gate`, `O > best + margin` | The oracle paths agree with each other better than either agrees with m1. m1 is the outlier. |
| `oracle-artifact` | `O < oracle_agreement`, `best >= engine_gate`, `worst < engine_gate - margin` | m1 matches one oracle path and misses the other by more than the margin: the missed path is the artifact. Correct the harness, **not** a gate. |
| `oracle-ambiguous` | otherwise | The oracle paths disagree and m1 is not clearly closer to either. Needs more evidence (per-layer dumps, a third path). |
| `insufficient-evidence` | either oracle path or an m1 path missing | Nothing can be concluded yet. |

Defaults: `engine_gate = 0.999` (the existing Q8_0 parity gate),
`oracle_agreement = 0.9999` (two runs of the same codebase should agree much
more closely than the gate), `margin = 0.002`. These are attribution
thresholds in the new script only; **no release-gate threshold is changed**.

Per-layer evidence narrows an `engine-bug` verdict:

- `layer_diff.py --json` aligns llama.cpp per-layer input embeddings with
  m1infer `hidden` dumps and reports `first_diverging` / `peak_incremental`.
  The harness reads those files and puts the first diverging layer in
  `stage_hint`.
- For qwen4exp, Metal and the CPU tracer can both dump
  `hidden,router,ffn_out`; `stage_diff.py` compares them at the same stage.
  A router divergence at layer L points at routing, an `ffn_out` divergence
  with matching router output points at the expert GEMM.

## The harness

`scripts/moe_oracle_attribution.py` has two halves; neither loads a model.

### `plan` - exact commands per path

```bash
python3 scripts/moe_oracle_attribution.py plan \
    --arch qwen35moe --model <Qwen3.6-35B-A3B.gguf> \
    --m1infer build/src/cli/m1infer \
    --oracle ~/llama-nightly/llama-server \
    --vocab <vocab> --outdir /tmp/moe-attr/qwen35moe
```

It prints one block per path:

- `oracle-cpu-moe`: `llama-server ... --n-cpu-moe 999 ...` plus the two
  `/completions` requests (`n_predict=1, n_probs=<vocab>` for the full-vocab
  first-token vector; `n_predict=32, n_probs=5` for the greedy chain).
- `oracle-gpu-moe`: the same without the override. It is marked
  **UNAVAILABLE** until `--gpu-moe-ok` is passed, because most MoE models in
  this repo do not fit experts on a 16 GiB GPU; use a model small enough to
  keep them there.
- `m1-metal`: `m1infer bench ... --dump-logits ...` with stdout/stderr kept.
- `m1-cpu-tracer`: the same with `--cpu-oracle` for `qwen4exp`; for
  `qwen35moe`/`gemma4` it is **UNAVAILABLE** with the reason.

Artifact layout (all consumed by `compare --dir`):

```
<path>.first.json    oracle full-vocab first-token logprobs
<path>.tokens.json   oracle 32-token greedy ids
m1-metal.logits.f32  m1infer first-token logits
m1-metal.log         m1infer bench output (generated_token_ids)
m1-cpu-tracer.*      qwen4exp CPU tracer (same shape)
<path>.layer.json    optional layer_diff.py --json evidence
```

### `compare` - classify saved artifacts

```bash
python3 scripts/moe_oracle_attribution.py compare --dir /tmp/moe-attr/qwen35moe
python3 scripts/moe_oracle_attribution.py compare --dir /tmp/moe-attr/qwen35moe --json
```

It reports pairwise cosine, top-1 agreement, token-chain match and first
divergence, then a verdict from the table above. Vectors are compared over the
**common token ids** and `coverage_a/coverage_b` is reported, so a truncated
oracle response cannot silently look like agreement. (The bench suite's
`oracle_full_logprob_vector` zero-fills missing ids, i.e. treats them as
probability 1; with `n_probs=vocab` they should all be present, but a truncated
response would distort the cosine. This harness does not inherit that
assumption.)

### Unit tests

```bash
python3 scripts/test_moe_oracle_attribution.py
```

Pure logic only: math, artifact parsing, every classification branch, plan
availability per architecture, and the CLI. No models, no GPU, no oracle.

## Static findings (no model needed)

- **The current MoE oracle is a mixed CPU/GPU path.** Only routed-expert
  tensors move to CPU; routing and the shared expert stay on Metal
  (`common/common.h:1300`). Treating `--n-cpu-moe 999` as "the CPU reference"
  overstates what it is.
- **The expert arithmetic really is different.** CPU ggml quant dot products
  and reduction order vs m1infer's gather-GEMM is not a like-for-like
  comparison, so a residual cannot be assigned to m1infer until the two
  oracle paths are compared with each other.
- **m1infer has no MoE CPU tracer for the two failing models.** The
  "m1infer's own CPU tracer" leg of the acceptance criteria exists only for
  qwen4exp today. For Qwen3.6 and Gemma-4 the attribution rests on
  CPU-oracle vs GPU-oracle vs m1 Metal, plus `layer_diff.py` per-layer
  evidence against the oracle.
- **No engine bug is named yet.** Nothing in the static reading of the MoE
  path shows a concrete defect that can be fixed without a real-model
  measurement; the metadata audit (#128) already checked the routing scalars
  and found them matching. If the validation phase returns `engine-bug`, the
  stage hint from `layer_diff.py` names it.
- **Static verdict: PENDING.** The residual cannot be classified without
  running the models.

## Real-model validation matrix (PENDING)

Run on a quiet host in the validation phase. `BUILD=build/src/cli/m1infer`,
`ORACLE=~/llama-nightly/llama-server`, `MODEL` from the bench suite's model
directory, and the same counting prompt the gate uses:

```bash
PROMPT="Count from one to one hundred, separating each number with a comma: 1, 2, 3,"
```

### 1. Qwen3.6-35B-A3B (`qwen35moe`) - residual ~0.930

```bash
python3 scripts/moe_oracle_attribution.py plan \
    --arch qwen35moe --model "$MODEL" --m1infer "$BUILD" --oracle "$ORACLE" \
    --vocab <vocab> --gpu-moe-ok --outdir /tmp/moe-attr/qwen35moe
# run the printed oracle + m1 commands (one port per oracle path)
python3 scripts/moe_oracle_attribution.py compare --dir /tmp/moe-attr/qwen35moe --json
```

`--gpu-moe-ok` only if the experts fit on the GPU for this model; otherwise
this is a two-path run and is reported as such. Expected evidence: pairwise
`O`, `Mc`, `Mg` and a verdict. A small `O` with `Mg > Mc` means the CPU-MoE
oracle path is the outlier; `O` near 1 with both `M*` below the gate means
engine.

### 2. Gemma-4-26B-A4B (`gemma4` MoE) - residual ~0.985

Same command with `--arch gemma4`. Gemma's router scale and down-scale are
already audited as matching (#128), so a divergence here is more likely in the
expert GEMM or the oracle path than in routing metadata.

### 3. Qwen4-35B-A3B (`qwen4exp`) - the one model with all three m1infer-relevant paths

```bash
python3 scripts/moe_oracle_attribution.py plan \
    --arch qwen4exp --model "$MODEL" --m1infer "$BUILD" --oracle "$ORACLE" \
    --vocab <vocab> --outdir /tmp/moe-attr/qwen4exp
python3 scripts/moe_oracle_attribution.py compare --dir /tmp/moe-attr/qwen4exp --json
```

Here `m1-cpu-tracer` (the `Qwen4ExpRunner` tracer) is a genuine m1infer CPU
reference. If Metal matches the tracer but neither matches the CPU-MoE
oracle, the oracle path is implicated. If Metal and the tracer disagree, it
is an engine bug independent of the oracle.

### 4. Per-layer localization (for an `engine-bug` verdict)

```bash
M1INFER_STAGE_DUMP=hidden M1INFER_STAGE_DUMP_DIR=/tmp/dumps/m1 \
    "$BUILD" bench --model "$MODEL" --prompt "$PROMPT" --max-tokens 1
python3 scripts/layer_diff.py --oracle /tmp/dumps/oracle --m1 /tmp/dumps/m1 \
    --json > /tmp/moe-attr/qwen35moe/m1-metal.layer.json
python3 scripts/moe_oracle_attribution.py compare --dir /tmp/moe-attr/qwen35moe
```

For qwen4exp, dump `hidden,router,ffn_out` from both Metal and `--cpu-oracle`
and diff each stage with `scripts/stage_diff.py`.

### Phase exit criteria

- Every residual has a verdict from the table, backed by the saved artifacts.
- An `oracle-artifact` verdict corrects the harness without changing a gate.
- An `engine-bug` verdict names the first diverging stage and is filed as an
  engine issue (not done here: the stage is unknown until the runs happen).
- `oracle-ambiguous` is resolved by a third path or per-layer evidence, not by
  lowering a threshold.

## What changed in this ticket

- Added `scripts/moe_oracle_attribution.py` and
  `scripts/test_moe_oracle_attribution.py`.
- Added this note.
- No release-gate threshold changed. No model loaded. No engine code changed.
