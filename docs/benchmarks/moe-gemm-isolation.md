# MoE gather-GEMM isolation microbenchmark (#220)

Isolates the MoE gather-GEMM kernels (`moe_gate_up_gemm`, `moe_down_gemm` in
`shaders/50_moe_gemm.metal`) from expert streaming so a kernel change can be
judged on its own. Built to re-judge the gate+up A-staging fusion, which three
end-to-end A/Bs could not resolve: the MoE path is expert-I/O-bound, so a GEMM
delta disappears in the tok/s noise (see
`docs/research/2026-12-22-ranked-lever-backlog.md`, sub-lever 2 and "Do not
re-attempt").

## Method

- Weights are **resident** for the whole run (every expert in the Expert Cache,
  pool 0, no Prefill Staging Ring, no I/O). The routing scratch
  (`sorted_pairs`, `tile_info`, the indirect dispatch args) is primed **once**
  by a full `encode_moe_forward`, then the timed windows encode only the
  gather-GEMM dispatches through the experimental
  `MoEKernels::encode_moe_gemm_bench` entry point. No binning, no expert
  transfer, no token reduction in the timed region.
- Shapes: `M` tokens in `{1, 8, 16, 32, 64, 128, 256, 512}`, `d_model = 2048`,
  `d_ff = 512`, `top_k = 8`, 8 experts, pairs `= M * top_k` (`8 … 4096`) routed
  round-robin so every expert bucket has an even pair count. `M = 1` is the
  decode regime (one routed pair per expert) added for bucket #208. Gate/up is IQ4_XS, down is
  IQ4_NL (the real Qwen/Gemma split), SwiGLU, F16 activations.
- Statistics: **median of 5** GPU-timestamped windows (`commit_and_wait_gpu_ms`,
  i.e. `GPUEndTime - GPUStartTime`) per kernel, 8 dispatches per window, two
  warm-up windows discarded. The 1-minute load average is sampled per window;
  a window above the `2.0` quiet ceiling is dropped (`OK` / `PROVISIONAL` /
  `INVALID`, same convention as `docs/benchmarks/gemm-throughput.md`).
  `M1INFER_QUIET_LOAD_MAX` overrides the ceiling so a contended shared host can
  still record labelled `PROVISIONAL` samples instead of dropping every window.
- TFLOP/s: `2 * M * N * K / seconds` per GEMM. Gate+up is two GEMMs over the
  gathered rows (`2 * 2 * pairs * d_ff * d_model`); down is one
  (`2 * pairs * d_model * d_ff`). The pure math lives in
  `tests/moe_gemm_bench_math.hpp` and is unit-tested by
  `tests/test_moe_gemm_bench_math.cpp`.
- A/B: the production gate/up kernel and the fused-A variant alternate window
  by window in one process, so both see the same host state; the report prints
  each median and the signed relative delta. The two variants are also run once
  each and their `h_out` compared: bit-identical (`h_max_abs = 0`) in every
  shape, so the A/B is a pure schedule comparison.

## Variant under test

`moe_gate_up_gemm_fused_a` (experimental, `shaders/50_moe_gemm.metal`): one
gathered A stage per K serves both projections. Per K it computes gate against
the staged A, restages only B (up) through the single B stage buffer, computes
up, then stages the next A and gate B. Same tile, same accumulation order and
same epilogue as `moe_gate_up_gemm`; the production kernel is untouched.

## Commands

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DM1INFER_PERF_TESTS=ON
cmake --build build --target test_moe_gemm_bench_math test_moe_kernels -j8

# Pure harness math (no GPU):
./build/tests/test_moe_gemm_bench_math

# Isolation bench + gate/up A/B (GPU; run serially, not next to a build):
./build/tests/test_moe_kernels --test-case="*isolation*"
```

## Host

- Apple M1, 16 GiB, macOS 26.6.2 (25G83), AC power.
- Release build (`-O3 -mcpu=apple-m1`), `-DM1INFER_PERF_TESTS=ON`.
- Measured 2026-12-23 ~12:37 local: 1-minute load average **1.50-1.54** (below
  the 2.0 ceiling, so every row is `OK`). A repeat run at load 1.62 agreed
  within ~1.5% on every median.

## Results: gate+up A/B and down, median TFLOP/s

| Tokens | Pairs | Tiles | Gate/up baseline | Gate/up fused-A | A/B delta | Down |
|---:|---:|---:|---:|---:|---:|---:|
| 64  | 512  | 8  | **0.989** | 0.755 | **-23.7%** | 0.951 |
| 128 | 1024 | 8  | **0.989** | 0.762 | **-23.0%** | 0.959 |
| 256 | 2048 | 16 | **0.988** | 0.742 | **-24.9%** | 0.967 |
| 512 | 4096 | 32 | **0.982** | 0.745 | **-24.1%** | 0.977 |

`h_max_abs = 0` for the baseline-vs-fused `h_out` in every shape.

### Decode-regime shapes (M = 1 … 32, #208)

Added for bucket #208: at `M = 1` every expert has one routed pair, yet the
gather-GEMM still runs the 64-row tile and its grid is identical to `M = 64`.
Measured on a **contended** host (load 2.08-2.39, `M1INFER_QUIET_LOAD_MAX=8`, so
`PROVISIONAL`), per-dispatch ms derived from the median TFLOP/s:

| M | pairs | gate_up ms | down ms | gate_up TFLOP/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 1.99 | 1.04 | 0.0169 |
| 8 | 64 | 1.99 | 1.05 | 0.135 |
| 16 | 128 | 2.00 | 1.06 | 0.268 |
| 32 | 256 | 2.05 | 1.08 | 0.524 |
| 64 | 512 | 2.17 | 1.13 | 0.990 |

Useful work grows 64x from M=1 to M=64 while time grows 9%: the kernel is
weight-staging bound, so the M=1 dispatch is ~98% wasted rows. This is the
decode gather-GEMV headroom recorded in
[`../research/2026-12-23-qwen36-bucket.md`](../research/2026-12-23-qwen36-bucket.md).

## Verdict: reject the gate+up A-staging fusion

The fusion is **numerically identical and 23-25% slower** at the GEMM level
across the whole shape set - it does not clear a meaningful gain, it is a
regression. The end-to-end +0.1% was masking a real kernel-level loss, not a
real kernel-level win.

Why: the fused loop keeps both 8x8 accumulator sets (`acc_g[4][2]` and
`acc_u[4][2]`) live inside one loop body together with the A/B staging
registers, while the baseline loop only touches one set per K loop. The extra
register pressure costs more than the halved A staging saves, and the A stage
was never the limiter (the dense GEMM after-tables found the same:
staging/dequantization is a small fraction next to the matrix-unit time). The
barrier count per K is unchanged (2 per compute in both schedules), so the
fusion buys no synchronization either.

No follow-up is warranted on this variant. If A staging is revisited, it needs
a schedule that does not double the live accumulator footprint (e.g. two
threadgroups, one per projection, sharing a staged A through a common buffer).

## Where this harness can go next

- Per-kernel numbers are now separable from expert streaming, so the other
  MoE sub-levers (parallel `moe_count_and_bin`, fused down epilogue reduction)
  can be A/B'd here before touching the runner.
- The down kernel is timed on the same shape set; it is the second half of
  any future gather-GEMM change.
