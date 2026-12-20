# Stage diagnostics (`M1INFER_STAGE_*`, #49)

Opt-in tooling for parity and throughput work: per-stage GPU timing and
stage dumps that can be diffed between runs. Off by default, with no output
and no effect on results.

## Per-stage timing

```bash
M1INFER_STAGE_PROFILE=1 build/src/cli/m1infer bench --model M.gguf \
    --prompt-tokens 128 --max-tokens 4 --temperature 0
```

At exit a table is printed to stderr with, per stage, total ms, share of the
recorded time, lap count and average.

Stage names are per layer, with the layer type in the name (what makes hybrid
models readable):

| stage | where it is recorded |
| --- | --- |
| `prefill.embed`, `prefill.L<n>.<attn\|gdn>`, `decode.L<n>.<attn\|gdn>`, `decode.lm_head` | dense Qwen runner |
| `moe.L<n>.<attn\|warm\|miss\|wave\|wave_final\|wave1\|prefetch\|moe_deferred>`, `moe.router`, `moe.lm_head`, `moe.tail` | Expert-Streamed Gemma and Qwen MoE runners |
| `{prefill,decode}.ssm.<stage>_encode`, `ssm.{attn,moe}_gpu`, `ssm.io_wait`, `ssm.router_topk`, `ssm.expert_prepare` | Qwen4 Expert-Streamed SSM layer |
| `{prefill,decode}.{attn,ffn}.<stage>_encode`, `attn.layer{1,2}_gpu`, `moe.io_wait`, `moe.router_topk` | Qwen4 Expert-Streamed attention layer |
| `{prefill,decode}.{ple_host,ple_gather,embed}`, `output_head.*` | Qwen4 host-side PLE, embedding and LM head |

`moe.io_wait` is CPU wall time spent waiting for an expert streaming batch
(NVMe) to land, i.e. decode time that is not hidden behind GPU work.

`gdn` marks GatedDeltaNet/SSM layers, `attn` full-attention layers.

Numbers come from the command buffer's own GPU start/end timestamps, so they
measure GPU execution rather than CPU encode time; `moe.router` is the
exception (CPU router top-k, measured as wall time). Expert-streaming I/O
waits are not attributed to a stage.

## Stage dumps and diffing

```bash
M1INFER_STAGE_DUMP=hidden,router,logits \
M1INFER_STAGE_DUMP_DIR=/tmp/dumps/before \
    build/src/cli/m1infer bench --model M.gguf --prompt "..." --max-tokens 1
# ... change a kernel, then dump again into /tmp/dumps/after ...
python3 scripts/stage_diff.py /tmp/dumps/before/hidden__chunk4_pos0_L12.f32 \
                            /tmp/dumps/after/hidden__chunk4_pos0_L12.f32 --top 8
```

`stage_diff.py` prints length, cosine, max/mean absolute difference, RMS and
the worst offending indices with their values on both sides (`--json` for
machine-readable output). Dumps are headerless little-endian f32; the
`manifest.txt` in the dump directory lists every file with its stage, tag,
element count and source dtype.

Dumpable stages are `hidden` (activation after each layer), `router` (router
logits, Expert-Streamed models), `ffn_out` (the FFN branch output after the
sandwich norms, before it is added to the residual) and `logits` (LM-head
output, cold and warm paths). `all` dumps every stage.

The dense Gemma4 runner dumps `hidden` per layer too. Its activation scratch
is `MTLHeap`-aliased, and aliasing resolves per command buffer, so a plain
CPU read (or a blit in a separate command buffer) can see a different alias
than the kernels did. Those dumps are therefore copied out with a GPU blit
encoded in the same command buffer as the layer (`DenseKernels::readback`),
and enabling them splits the chunk command buffer at layer boundaries.

Dumps are read after the producing command buffer completed, so they are
consistent; each dump costs a command-buffer wait, so use them on single
runs, not benchmarks. To compare two prefill chunk sizes, compare the
`logits` dump of the same last position: per-chunk hidden dumps have
different row counts and do not line up.

## Per-layer oracle diff (`layer_diff.py`, #109)

`stage_diff.py` compares two dumps of the *same* stage. To localize a parity
residual against `llama.cpp`, `layer_diff.py` instead aligns the oracle's
**per-layer input embeddings** with m1infer's `hidden` dumps and reports both
the accumulated agreement and the error each layer itself adds:

```bash
# m1infer side: hidden after every layer, one prompt, one run.
M1INFER_STAGE_DUMP=hidden M1INFER_STAGE_DUMP_DIR=/tmp/dumps/m1 \
    build/src/cli/m1infer bench --model M.gguf --prompt "..." --max-tokens 1

# Oracle side: one file per layer input, written by an instrumented
# llama.cpp build (e.g. from the eval callback: layer L's inpL tensor).
# Headerless little-endian f32, layer_0.f32 = embedding input to layer 0,
# layer_L.f32 = input to transformer layer L.

python3 scripts/layer_diff.py --oracle /tmp/dumps/oracle --m1 /tmp/dumps/m1 \
    --threshold 0.01
# or machine-readable:
python3 scripts/layer_diff.py --oracle /tmp/dumps/oracle --m1 /tmp/dumps/m1 --json
```

Both sides are headerless little-endian f32 (m1infer writes f32 even when the
source activation is f16) and are compared as flat vectors over their common
prefix. Oracle files are `layer_<L>.f32` (zero padding allowed); use repeated
`--oracle-layer L=PATH` for a differently named dump. If the dump directory
holds several `(chunk, pos)` runs, select one with `--chunk`/`--pos`; with a
single run they are inferred.

m1infer's `hidden` dump for layer `L` is the activation **after** layer `L`,
while `layer_L.f32` is the input **to** layer `L`, so the default alignment is
oracle layer `L+1` for m1 layer `L` (`--oracle-offset 1`). Pass
`--oracle-offset 0` if the oracle files are layer *outputs* instead. Layer 0 of
the oracle (the embedding) has no m1 counterpart, so the first aligned m1
layer reports no incremental columns (there is no previous state to diff).

| column | meaning |
| --- | --- |
| `accum_cos` | `cos(m, o)`: accumulated agreement of the state at this layer |
| `accum_rel` | `||m - o|| / ||o||`: accumulated relative error |
| `incr_cos` | `cos(m_L - m_{L-1}, o_L - o_{L-1})`: agreement of the layer update |
| `incr_rel` | `||(m_L - m_{L-1}) - (o_L - o_{L-1})|| / ||o_L - o_{L-1}||`: error the layer itself introduces |

The incremental error is the signal, not the accumulated cosine: a layer that
merely propagates an upstream error has `incr_rel` near zero, while the layer
that first computes something different spikes. The report names the first
layer whose `incr_rel` exceeds `--threshold` (default `0.01`) and the peak
incremental layer. Exit codes: `0` on a successful comparison, `1` on an
unreadable or mismatched dump, and `2` with `--fail-on-divergence` when a
layer crossed the threshold.

This is dev-only on-demand tooling: it needs real model weights and an oracle
binary, so it belongs to the Python tier, not the offline `ctest` suite. Its
own unit tests (synthetic dumps, no models) run standalone:

```bash
python3 scripts/test_layer_diff.py
```
