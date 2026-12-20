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
