# Stage diagnostics (`M1INFER_STAGE_*`, #49)

Opt-in tooling for parity and throughput work: per-stage GPU timing and
stage dumps that can be diffed between runs. Off by default, with no output
and no effect on results.

## Prefix Store restore trace (`M1INFER_PREFIX_TRACE`, #185)

`M1INFER_PREFIX_TRACE=1` prints one line per Prefix Store restore and spill to
stderr, splitting a warm turn's restore into the pieces that matter when a
branch is evicted and returned to:

```
[prefix-bind]    pages_evicted=105 tip_spills=2 hist_spills=9 cow=0 active_pages=386 ...
[prefix-restore] restored seg=3 tokens=96260 pages=377 skip_pages=272 runs=2
                 kv_mib=446.2 read_ms=293.96 read_mib_s=1518.1 bind_ms=1389.73
                 commit_ms=0.34 lookup_ms=0.65 ram_lookup_ms=0.03 total_ms=1684.71
                 cp_bytes=52690944
[prefix-spill]   tokens=96260 pages=377 tip=0 cp=1 flush_ms=859.40 store_seg=3 ...
```

`skip_pages` are the pages reused from the resident radix match (only the
missing tail is read), `bind_ms` is `PrefixCache::begin_branch_write` including
any eviction/spill, and `flush_ms` is a synchronous Prefix Store write. The
same switch is off by default and changes no result.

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
| `moe.L<n>.<attn\|warm\|miss\|wave\|wave_final\|wave1\|prefetch\|moe_deferred\|joined_moe\|joined_shared\|joined_attn\|joined_gap\|event_wait>`, `moe.deferred`, `moe.router`, `moe.router_readback`, `moe.lm_head`, `moe.tail` | Expert-Streamed Gemma and Qwen MoE runners |
| `{prefill,decode}.ssm.<stage>_encode`, `ssm.{attn,moe}_gpu`, `ssm.io_wait`, `ssm.router_topk`, `ssm.expert_prepare` | Qwen4 Expert-Streamed SSM layer |
| `{prefill,decode}.{attn,ffn}.<stage>_encode`, `attn.layer{1,2}_gpu`, `moe.io_wait`, `moe.router_topk` | Qwen4 Expert-Streamed attention layer |
| `{prefill,decode}.{ple_gpu,ple_prepare,ple_gather,embed}`, `output_head.*` | Qwen4 PLE (Metal projection/norm/conv, host staging and table gather), embedding and LM head |

`moe.io_wait` is CPU wall time spent waiting for an expert streaming batch
(NVMe) to land, i.e. decode time that is not hidden behind GPU work.

The joined MoE command buffer (#221) is decomposed further:
`joined_moe` (routed GEMV/GEMM + residual), `joined_shared` (Qwen shared expert
/ Gemma dense branch + router), `joined_attn` (attention math) and
`joined_gap` (GPU span not covered by a sampled pass). `event_wait` is the
host-observed exposure of the expert-I/O event wait
(`wall(commit..complete) - GPU span`): the GPU timestamp window starts after
the wait, so it is an upper bound. This GPU cannot sample counters per dispatch,
so each phase is a separate compute pass **inside the same command buffer**,
ordered with an `MTLFence` and timestamped at pass boundaries through
`MTLComputePassDescriptor` sample buffer attachments. All of it is inert
unless `M1INFER_STAGE_PROFILE` is set (and the device exposes the timestamp
counter set), and greedy output is unchanged.

`gdn` marks GatedDeltaNet/SSM layers, `attn` full-attention layers.

Numbers come from the command buffer's own GPU start/end timestamps, so they
measure GPU execution rather than CPU encode time; `moe.router` is the
exception (CPU router top-k, measured as wall time). Expert-streaming I/O
waits are not attributed to a stage.

Decode (single-token) router work (ticket #122): the router top-k runs on the
GPU with the top-k shader and `moe_router_finalize` resolves each routed
expert's slot-table row offset on the GPU. The full router-logits row is no
longer read back; only the `top_k` expert ids and weights are copied so the
host Expert Cache admission policy keeps its usual lookups, measured as
`moe.router_readback`. `moe.router` therefore only appears for prefill (Mode A)
chunks and host fallback paths. The GPU finalize dispatches are part of the
layer's attention command buffer, so their time is inside `moe.L<n>.attn`
rather than a separate stage.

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
logits, Expert-Streamed models), `router_ids` / `router_weights` (the selected
expert ids and their renormalized weights, written as f32), `ffn_out` (the FFN
branch output after the sandwich norms, before it is added to the residual)
and `logits` (LM-head output, cold and warm paths). `all` dumps every stage.

The qwen4exp runners dump `hidden` too: the Metal runner writes the
Hyper-Connection residual streams after each layer (`[tokens, hc*d_model]`,
F16 converted to F32) and the CPU tracer writes the same streams in F32. Both
use the `chunk<N>_pos<P>_L<L>` tag, so a Metal dump can be diffed directly
against the CPU oracle with `layer_diff.py`; see
[`qwen4exp-parity-proof.md`](qwen4exp-parity-proof.md).

The qwen4exp runners also dump the router decision, from both the full-attention
and the SSM MoE paths: `router` (the `[n_experts]` logits row), `router_ids`
(selected ids) and `router_weights` (renormalized weights). Each row is one
token, so the tag is `chunk1_pos<P>_L<L>` and a cold chunk lines up with a step
run. `scripts/router_diff.py --metal M --cpu C` compares two directories and
reports, per (pos, layer), the selection margin (k-th selected logit minus the
first rejected), the largest logit difference and the expert-set difference:

```bash
M1INFER_STAGE_DUMP=router,router_ids,router_weights \
M1INFER_STAGE_DUMP_DIR=/tmp/dumps/metal Q4EXP_METAL=1 \
  build/tests/verify_live_qwen4exp_forward <model> ids.txt metal.bin
M1INFER_STAGE_DUMP=router,router_ids,router_weights \
M1INFER_STAGE_DUMP_DIR=/tmp/dumps/cpu Q4EXP_KV_F16=1 \
  build/tests/verify_live_qwen4exp_forward <model> ids.txt cpu.bin
python3 scripts/router_diff.py --metal /tmp/dumps/metal --cpu /tmp/dumps/cpu \
  --pos 2 --layer-min 28 --layer-max 35
```

A selection differs only when the margin is smaller than the logit
difference; that is a near-tied router flipping on a rounding difference, not
a tie-break rule. Its unit tests run standalone:
`python3 scripts/test_router_diff.py`.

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

## Dispatch attribution: waits and encoders per token (#121)

With `M1INFER_STAGE_PROFILE=1` the profile table ends with a dispatch summary:

```
[stage] dispatch                       waits=164  encoders=4  tokens=2
[stage] waits_per_token                     82.00  (waits=164 / tokens=2)
[stage] encoders_per_token                   2.00  (encoders=4 / tokens=2)
```

- A **wait** is one `commit_and_wait` / `wait_completed` (including the
  `*_gpu_ms` variants and the blit in `readback`).
- An **encoder** is one `begin_compute_encoder`.
- Counts are attributed per **decode token**: each runner opens a token scope
  in `decode_step`, so prefill waits are not folded into the decode ratio. Only
  command-buffer boundaries are counted, not individual dispatches inside a
  shared encoder.

Counting is off unless the profile table is requested (`DenseKernels` pays one
relaxed flag load per event otherwise), and it changes no result. If no decode
token was recorded the per-token rows are reported as unavailable.

Deferred-miss decode (#123) is why warm decode is close to one wait per
token. A decode token is encoded into a single command buffer: each layer is
one compute encoder that runs attention, GPU router top-k/finalize and the
routed MoE against a slot table built from Expert Cache peeks, so the host
never round-trips between layers. The GPU writes one miss flag per layer; the
host reads them after the token's single wait and only replays the token
through the classic per-layer path (with expert I/O waits) when a flag says a
routed expert was not resident. The optimistic pass is attributed to
`moe.deferred`; a replay also records the usual per-layer stages. Warm decode
is therefore `waits_per_token = 1`; a token that misses pays the optimistic
pass plus the classic replay.

## Dispatch-latency microbench (#121)

```bash
cmake -B build -DM1INFER_PERF_TESTS=ON
cmake --build build --target test_dispatch_latency
./build/tests/test_dispatch_latency --test-case='*[perf]*'
```

An empty kernel (`empty_dispatch` in `shaders/smoke.metal`) is encoded with a
varying number of kernels per command buffer, encoders per command buffer and
threadgroups per dispatch. Each row is the median of 7 trials (3 warm-up) of:

- `gpu_ms`: the command buffer's own GPU timestamps
  (`GPUEndTime - GPUStartTime`);
- `cpu_ms`: the commit → `waitUntilCompleted` round trip.

The case prints a table and does not gate: latency depends on host state. It
prints the load average, and a loaded host (load > 0.25 × cores) marks the run
PROVISIONAL; re-run on a quiet host for final numbers.

Measured on a 16 GiB M1 (8 cores) at load average 3.08, so **PROVISIONAL**:

```
config                  kernels encoders  tgroups      gpu_ms gpu_us/kern      cpu_ms cpu_us/kern
empty command buffer          0        0        0         n/a         n/a      0.0198         n/a
kernels/CB                    1        1        1      0.0036        3.62      0.1564      156.42
kernels/CB                    2        1        1      0.0044        2.21      0.1503       75.15
kernels/CB                    4        1        1      0.0064        1.60      0.1498       37.45
kernels/CB                    8        1        1      0.0106        1.33      0.1715       21.43
kernels/CB                   16        1        1      0.0189        1.18      0.1867       11.67
kernels/CB                   32        1        1      0.0356        1.11      0.2028        6.34
kernels/CB                   64        1        1      0.0915        1.43      0.3360        5.25
kernels/CB                   82        1        1      0.1183        1.44      0.3016        3.68
kernels/CB                  128        1        1      0.1839        1.44      0.4287        3.35
encoders/CB                  82        1        1      0.1187        1.45      0.3650        4.45
encoders/CB                  82        2        1      0.1187        1.45      0.3664        4.47
encoders/CB                  82        4        1      0.1183        1.44      0.3189        3.89
encoders/CB                  82        8        1      0.1188        1.45      0.3635        4.43
encoders/CB                  82       16        1      0.1185        1.45      0.3671        4.48
encoders/CB                  82       41        1      0.1187        1.45      0.3633        4.43
encoders/CB                  82       82        1      0.1185        1.44      0.3182        3.88
threadgroups                  8        1        1      0.0111        1.39      0.2154       26.93
threadgroups                  8        1       16      0.0114        1.42      0.2169       27.11
threadgroups                  8        1       64      0.0115        1.44      0.2164       27.05
threadgroups                  8        1      256      0.0130        1.62      0.2185       27.31
threadgroups                  8        1     1024      0.0282        3.53      0.2331       29.14
threadgroups                  8        1     4096      0.0619        7.74      0.2634       32.93
82 CBs x 1 kernel            82        1        1      0.3547        4.33     17.6140      214.80
```

What the table shows (provisional, same host):

- An empty command-buffer round trip is ~0.02 ms, and a wait costs
  ~0.15–0.22 ms of CPU time. 82 un-amortized waits are ~17.6 ms/token in an
  empty workload.
- Batching kernels into one command buffer amortizes both: 82 empty kernels in
  one buffer take ~0.12 ms of GPU time (~1.44 µs each) versus ~0.35 ms
  (~4.33 µs each) across 82 buffers.
- Encoders per command buffer make no measurable difference in this range.
- Per-kernel GPU time is flat to ~64 threadgroups and then grows with the grid
  (occupancy), so small decode dispatches are dispatch-bound while wide ones
  are occupancy-bound.
- The ~1.5–2 ms attributed to each decode wait is therefore not the empty
  dispatch floor measured here; it includes GPU execution and queueing behind
  real kernels.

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
`--oracle-layer L=PATH` for a differently named dump. The oracle directory may
also hold m1infer-style `hidden__*.f32` stage dumps (for example the qwen4exp
CPU tracer): those are layer outputs, so the alignment offset defaults to 0.
If the dump directory holds several `(chunk, pos)` runs, select one with
`--chunk`/`--pos`; with a single run they are inferred.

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
