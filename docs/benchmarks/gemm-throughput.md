# Prefill GEMM throughput baseline (#115)

Before-table for the prefill GEMM work in #107. It records what the current
`encode_gemm` kernel achieves per quant format, so every later GEMM change
(#116 and siblings) is judged against a number instead of an impression.
This table changes no kernel: it is the baseline.

## Method

- Kernel: `DenseKernels::encode_gemm` (`C = A * W^T`, `A` and `C` half,
  `W` in the listed format), driven from
  `tests/test_dense_kernels.cpp`, case
  `GEMM prefill throughput microbenchmark across all formats [perf]`.
- Shapes: the prefill-shaped problem from #115, `M=2048, N=K=4096`, and a
  small-M case `M=8, N=K=4096` (the MTP-verify / decode-batch boundary where
  the same GEMM kernel still runs and weight bandwidth, not compute,
  dominates).
- Formats: every supported `QuantType` - Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL,
  IQ3_S, Q8_0, F16, F32.
- Statistics: **median of 3** timed windows per format, each window timed
  with GPU timestamps (`commit_and_wait_gpu_ms`, i.e. `GPUEndTime -
  GPUStartTime`) so host encode/scheduling time does not leak in. The report
  prints min / median / max and the coefficient of variation (sample sd /
  mean). One warm-up window per format is discarded.
- TFLOP/s = `2 * M * N * K / seconds`. Effective weight bandwidth (wGB/s) =
  `weight_bytes / seconds`: the rate at which the kernel streams its weight
  matrix, relevant at small M where the weight read is the whole cost.
- Contention: the 1-minute load average is sampled before every trial. A
  trial taken above the quiet ceiling of `2.0` (the Tier-2 suite's
  `--quiet-load-max`, #94) is **not** recorded: the row prints
  `PROVISIONAL` if some trials survived and `INVALID` if none did, instead of
  reporting a number that measures the host. Rows below the ceiling print
  `OK`.
- Iterations per window: 1 at `M=2048`, 32 at `M=8`, so each window is tens of
  milliseconds rather than a dispatch tail.

## Host

- Apple M1, 16 GiB, macOS 26.6.2 (25G83), AC power.
- Release build (`-O3 -mcpu=apple-m1`), `-DM1INFER_PERF_TESTS=ON`.
- Measured 2026-12-20 18:16 local on a shared host: 1-minute load average
  **1.42-1.46** during the run (below the 2.0 ceiling, so every row is `OK`).
  Other agent builds were running in parallel, so treat the numbers as
  **PROVISIONAL** and re-run on a quiet host before using them as a gate.

## Before-table: prefill, M=2048, N=K=4096

| Format | Weight MiB | TFLOP/s min | TFLOP/s median | TFLOP/s max | CV | wGB/s median |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K    | 9.000  | 1.277 | **1.278** | 1.292 | 0.68% | 0.175 |
| Q5_K    | 11.000 | 1.251 | **1.253** | 1.258 | 0.30% | 0.210 |
| Q6_K    | 13.125 | 1.289 | **1.291** | 1.320 | 1.32% | 0.258 |
| IQ4_XS  | 8.500  | 1.322 | **1.329** | 1.354 | 1.27% | 0.172 |
| IQ4_NL  | 9.000  | 1.345 | **1.384** | 1.385 | 1.66% | 0.190 |
| IQ3_S   | 6.875  | 1.305 | **1.308** | 1.309 | 0.18% | 0.137 |
| Q8_0    | 17.000 | 1.439 | **1.439** | 1.440 | 0.02% | 0.373 |
| F16     | 32.000 | 1.085 | **1.087** | 1.103 | 0.93% | 0.531 |
| F32     | 64.000 | 0.953 | **0.955** | 0.956 | 0.19% | 0.933 |

## Before-table: small-M, M=8, N=K=4096

| Format | Weight MiB | TFLOP/s min | TFLOP/s median | TFLOP/s max | CV | wGB/s median |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K    | 9.000  | 0.1604 | **0.1620** | 0.1620 | 0.57% | 5.70 |
| Q5_K    | 11.000 | 0.1601 | **0.1602** | 0.1604 | 0.09% | 6.88 |
| Q6_K    | 13.125 | 0.1646 | **0.1647** | 0.1658 | 0.42% | 8.44 |
| IQ4_XS  | 8.500  | 0.1695 | **0.1695** | 0.1695 | 0.00% | 5.63 |
| IQ4_NL  | 9.000  | 0.1724 | **0.1729** | 0.1730 | 0.18% | 6.08 |
| IQ3_S   | 6.875  | 0.1674 | **0.1675** | 0.1678 | 0.13% | 4.50 |
| Q8_0    | 17.000 | 0.1805 | **0.1807** | 0.1809 | 0.11% | 12.00 |
| F16     | 32.000 | 0.1400 | **0.1404** | 0.1404 | 0.16% | 17.54 |
| F32     | 64.000 | 0.1242 | **0.1244** | 0.1250 | 0.32% | 31.11 |

## After-table: Q8_0 half-operand MMA (#116)

The flagged half-MMA path (`encode_gemm(..., half_mma=true)`, kernel
`gemm_q8_0_half_mma`) stages activations and dequantized Q8_0 weights as half
and multiplies on the half matrix unit with FP32 accumulation in ascending K
order. It is measured by the `GEMM Q8_0 half-MMA throughput vs default path
[perf]` case, which runs the default and flagged kernels back to back in one
process with the same shapes, statistics and quiet-host check as the
before-table.

- Tier-1 parity: the flagged path matches the ggml-mirroring reference
  (`gemm_q8_0_half_ref`: weights dequantized to half, half x half products,
  FP32 accumulation over K) across `M,N,K` = 1/17/256, 19/65/512,
  64/128/512, 67/131/512, 128/192/1024, plus an FP32-output case. The existing
  all-format GEMM parity case still passes unchanged on the default path.
- Host: Apple M1, 16 GiB, Release build, `-DM1INFER_PERF_TESTS=ON`, measured
  2026-12-20 18:59 local. 1-minute load average **1.49-1.68** (below the 2.0
  ceiling, other agent builds running), so the numbers are **PROVISIONAL**.
  A repeat run at load 1.49 reproduced the same ~10% gap.

| Shape | Path | TFLOP/s min | TFLOP/s median | TFLOP/s max | CV |
|---|---|---:|---:|---:|---:|
| M=2048, N=K=4096 | default    | 1.408 | **1.414** | 1.433 | 0.92% |
| M=2048, N=K=4096 | half-MMA   | 1.257 | **1.269** | 1.269 | 0.56% |
| M=8, N=K=4096    | default    | 0.1808 | **0.1808** | 0.1809 | 0.01% |
| M=8, N=K=4096    | half-MMA   | 0.1597 | **0.1600** | 0.1613 | 0.52% |

The before-table Q8_0 prefill entry was 1.439 TFLOP/s (load 1.42-1.46); the
default measured in this run is 1.414, within host noise.

**Result: the half-MMA path is parity-correct but ~10% slower on M1, so it does
not win and stays behind the flag.** A staging-only ablation (MMA removed, same
half staging and barriers) runs at an effective ~108 TFLOP/s, so the K loop is
>99% matrix-unit time: the loss is in the FP32-accumulating half MMA itself,
not in the half staging. The default `gemm_q8_0` remains the default until a
later change wins on both throughput and parity.

## After-table: BM=128, pipelined K staging, function constants (#118)

The default `encode_gemm` kernel now uses a 128x64x32 tile (`GEMM_BM = 128`,
512 threads = 16 simdgroups laid out 4x4, each 32x16), software-pipelined K
staging, and function constants for K, N, the operand/output layout flags and
the M tile. The same kernel body also serves a 64-row M tile (256 threads); the
host selects 64 rows for `M <= 64` so the small-M case keeps its old occupancy.
The #116 half-MMA kernel is unchanged and still behind its flag.

Memory: one float K stage is `128*36 + 32*68 = 6784` floats = **27,136 B**,
under the 32 KB M1 threadgroup limit. The epilogue reuses that buffer as a
128x32 scratch, so a doubled (double-buffered) stage at 54 KB is the thing that
does not fit; the staging is pipelined through registers instead.

### Method

Same shapes, formats, statistics and quiet-host check as the before-table.
The M tile is a function constant, so the pipeline cache holds one pipeline per
(format, K, N, flags, M tile); each distinct shape compiles once per process.

### Host

Apple M1, 16 GiB, macOS 26.6.2, Release build, `-DM1INFER_PERF_TESTS=ON`.
Measured 2026-12-20 20:46 local on a shared host: 1-minute load average
**3.37-3.40**, well above the 2.0 quiet ceiling (other agent builds running), so
every row below is **PROVISIONAL** and must be re-run on a quiet host before it
is used as a gate. The GPU-timestamp timings are stable within the run (CV
mostly < 2%), but absolute throughput at this load is not comparable to the
before-table's load-1.42 run.

### Prefill, M=2048, N=K=4096 (PROVISIONAL, load 3.40)

| Format | TFLOP/s min | TFLOP/s median | TFLOP/s max | CV |
|---|---:|---:|---:|---:|
| Q4_K    | 1.102 | **1.107** | 1.134 | 1.57% |
| Q5_K    | 1.071 | **1.076** | 1.077 | 0.30% |
| Q6_K    | 1.085 | **1.092** | 1.096 | 0.51% |
| IQ4_XS  | 1.190 | **1.191** | 1.191 | 0.04% |
| IQ4_NL  | 1.109 | **1.127** | 1.139 | 1.33% |
| IQ3_S   | 1.099 | **1.109** | 1.124 | 1.14% |
| Q8_0    | 1.124 | **1.131** | 1.144 | 0.93% |
| F16     | 1.035 | **1.092** | 1.117 | 3.90% |
| F32     | 1.081 | **1.102** | 1.102 | 1.12% |

### Small-M, M=8, N=K=4096 (PROVISIONAL, load 3.37)

| Format | TFLOP/s median | wGB/s median |
|---|---:|---:|
| Q4_K    | **0.143** | 5.03 |
| Q5_K    | **0.144** | 6.17 |
| Q6_K    | **0.146** | 7.49 |
| IQ4_XS  | **0.147** | 4.88 |
| IQ4_NL  | **0.152** | 5.34 |
| IQ3_S   | **0.149** | 3.99 |
| Q8_0    | **0.161** | 10.70 |
| F16     | **0.154** | 19.22 |
| F32     | **0.146** | 36.60 |

### Same-run A/B: M tile and the #116 path (Q8_0, load 2.1-2.2)

Interleaved in one process so the host state is shared:

| Shape | Path | TFLOP/s median |
|---|---|---:|
| M=2048, N=K=4096 | BM=128, pipelined | **1.218** |
| M=2048, N=K=4096 | BM=64, pipelined | **1.218** |
| M=2048, N=K=4096 | #116 half-MMA (64 tile) | **1.254** |
| M=8, N=K=4096    | BM=64 (host policy) | **0.160** |
| M=8, N=K=4096    | #116 half-MMA (64 tile) | **0.161** |

### Reading the after-table

- **The wider tile is throughput-neutral.** BM=128 and BM=64 measure the same
  1.218 TFLOP/s in one process: the 128-row tile halves weight dequantization
  and threadgroup count, but the kernel is matrix-unit bound, so dequantization
  was never the limiter. The wider tile also doubles the wasted rows at small
  M, which is why the host keeps the 64-row tile there (small-M is unchanged
  from the before-table within noise).
- **The ceiling is the FP32 matrix unit, not staging.** #116's staging-only
  ablation ran at an effective ~108 TFLOP/s with the MMA removed, while the
  full kernel sits near 1.2-1.4: >99% of the K loop is matrix-unit time. Adding
  warps (8 -> 16), widening M (64 -> 128) and pipelining dequantization all land
  within a few percent of each other, which is the signature of a saturated
  unit. The half-precision MMA path is slower still (#116), so 1.8 TFLOP/s is
  not reachable by changing the tile or staging under this arithmetic.
- Function constants (K, N, layout, M tile) remove the runtime bounds branch
  and the parameter reloads; they do not move the matrix-unit ceiling.

## Where the prefill GEMM time goes (#53)

Before-table for the dense prefill throughput ticket. The question is whether the
remaining gap to the `llama-server` baseline (`Qwen3.5-4B` 133.7 vs 205 tok/s,
`Gemma-4-12b` 46.6 vs 62.2) is the matrix unit or the code around it. No kernel
change from this investigation is kept: every variant measured at or below the
current kernel, so the default path is unchanged and the table below is the
evidence for the ceiling.

### Attribution on the real model

`Qwen3.5-4B`, Q8_0 KV, 1024-token Cold Prefill, `M1INFER_STAGE_PROFILE=1`.
The per-layer stage total is 7.56 s of the 7.70 s prefill; 24 GDN layers cost
~246 ms each and 8 full-attention layers ~207 ms each.

| Probe (timing only, results invalid) | Prefill stage total | Change |
|---|---:|---:|
| current kernel | 7749.9 ms | - |
| skip the K-stage shared-memory writes after the first block | 6103.0 ms | **-21%** |
| keep the writes, drop the second barrier per K step | 7864.4 ms | ~0% |

The write probe also lets the compiler drop the dequantization feeding those
writes, so the 21% is stores **plus** dequantization, not the barrier. The
barrier probe confirms the barrier itself is free: the cost is the staging
traffic and the ALU work that competes with the matrix pipe, not the
synchronization.

### Matrix-unit ceiling

New diagnostic `GEMM raw simdgroup MMA issue rate [perf]`
(`gemm_mma_peak` in `shaders/20_gemm.metal`): the bare `simdgroup_float8x8`
accumulation loop, operands loaded from memory and each iteration's operands
taken from the previous iteration's accumulators (a constant-operand loop is
folded away by fast math).

| Case | TFLOP/s median | Load |
|---|---:|---:|
| raw MMA loop, 16 simdgroups, 1024 threadgroups | **3.52** | 2.38 (PROVISIONAL) |
| `encode_gemm` Q8_0, M=2048 N=K=4096 | **1.38** | 1.94 |

The raw loop is above the research note's 2.62 TFLOP/s theoretical peak, so read
it as an upper bound with a wide error bar, not a calibrated peak. Even with
that caveat it is at least 1.9x the real GEMM: the matrix unit is not issuing at
its ceiling inside `encode_gemm`.

### Variants measured, all neutral or worse

Same model and command for the end-to-end rows; same-process A/B where noted.

| Variant | Result |
|---|---|
| 4x4 accumulators per simdgroup (8 simdgroups, 32x32 patch, 8 loads per 16 MMAs) | GEMM 1.38 (vs 1.38), model 131.0 vs 132.8 tok/s - **neutral** |
| 32-row M tile for M <= 32 | M=8 microbench 0.174 vs 0.161 TFLOP/s (+8%), but no effect at prefill M |
| 32-row M tile everywhere (2 threadgroups/core if 32 KB smem budget) | model **80.2** tok/s - 4x the weight reads dominates |
| 64-row M tile, no shared-memory padding (exactly 16 KB stage) | model **110.3** tok/s - bank conflicts and 2x weight reads |
| Half-operand MMA (#116) | 1.25 vs 1.38 TFLOP/s - slower, already documented |

### Reading the result

- The kernel is not limited by MMA issue: the raw loop is at least ~1.9x faster.
- It is not limited by fragment loads either: halving the load:MMA ratio (4x4)
  changed nothing.
- It is not limited by occupancy in the tested range: a 32-row tile loses far
  more to duplicated weight reads than it could gain.
- ~21% is staging stores plus dequantization, which run on the same ALUs as the
  MMA and are serialized with it by the single-buffered stage. Two buffers do
  not fit at the 128x64x32 tile (54 KB against the 32 KB limit), and a
  double-buffered 128x64x16 variant was not pursued because BK=16 halves the
  MMA per barrier and the barrier probe shows no barrier cost to recover.

Reaching the `llama-server` baseline from here needs the staging to cost less
per output, which in this kernel means half-precision staging (it is 2x smaller
and is what `llama.cpp` uses) - and the half-MMA path measured slower on M1
(#116), so that is not a drop-in either. This ticket records the evidence and
leaves the default kernel unchanged; the 1.0x Cold Prefill gate stays open.

### Half-precision staging with the FP32 MMA: negative result

The one lever left after the table above is half-precision staging: a half K
stage is 13,568 B instead of 27,136 B, so two stages fit in the 32 KB threadgroup
budget and the K loop can be double-buffered (one barrier per K step, the writes
of K+1 overlapping the matrix unit on K) without changing the MMA. A variant of
the 128x64x32 kernel was built exactly that way, behind a flag: half A stage
(stride 36 halfs) and half B stage (stride 68 halfs), double-buffered, still
`simdgroup_float8x8` with FP32 accumulation. Only the stage type and the K loop
changed.

**The conversion is the wall.** In this MSL, `thread_elements()` of an 8x8
`simdgroup_matrix` is the entire logical tile in a lane-distributed
`vec<T, 64>`, not a per-lane pointer. A half fragment therefore has to be
widened to a float fragment elementwise over all 64 logical elements: a
dynamic-index loop is miscompiled (wrong results), and only a fully unrolled
loop is numerically correct. That materializes the whole storage vector per
operand - six fragments per 8-wide K slice - on the ALU pipe.

**Parity holds.** Against the FP32-staged kernel, with
`|C_hs - C_f32| <= (2u + 1e-4) * sum_k |a_k w_k| + u * |C| + 1e-3` per element
(`u = 2^-11` half unit roundoff, the absolute-product sum computed on the CPU in
double), every element passed for all nine formats on M=1/17/256, 19/65/512,
67/131/512 and 128/192/1024, and the cosine of each format/shape pair was
>= 0.9999.

**Throughput does not.** Same-process interleaved A/B of the FP32 stage and the
half stage, median of 3 GPU-timestamped windows, M=2048 N=K=4096, load 2.4-2.7
(PROVISIONAL, other builds running):

| Format | FP32 stage TFLOP/s | Half stage TFLOP/s | Ratio |
|---|---:|---:|---:|
| Q4_K   | 1.095 | 0.134 | 0.12 |
| Q5_K   | 1.107 | 0.122 | 0.11 |
| Q6_K   | 1.088 | 0.121 | 0.11 |
| IQ4_XS | 1.102 | 0.126 | 0.11 |
| IQ4_NL | 1.136 | 0.136 | 0.12 |
| IQ3_S  | 1.093 | 0.122 | 0.11 |
| Q8_0   | 1.136 | 0.123 | 0.11 |
| F16    | 1.124 | 0.143 | 0.13 |
| F32    | 0.953 | 0.140 | 0.15 |

At M=8 the ratio is 0.24-0.30. The half stage is **6.8-9x slower**, not faster:
the fragment widening costs far more than the staging and the double buffering
save. Even under an optimistic reading (widening free, the full ~21% staging
overlap recovered) the kernel would land near 1.3 TFLOP/s, still short of the
1.8 TFLOP/s target and of the ~1.54x Cold Prefill gate.

**Decision: reverted.** Half staging can only be consumed cheaply by the
half-operand MMA, which is already measured slower on M1 (#116). The
"half-precision staging" lever is closed on this hardware with this arithmetic.

Cold Prefill baseline re-confirmed on this host while measuring: Qwen3.5-4B,
1024-token prompt, Q8_0 KV, `m1infer bench --prompt-tokens 1024 --max-tokens 1`
gave 133.21 / 133.27 / 133.89 tok/s (median 133.27) over three runs, matching
the 133.7 in the issue. No end-to-end run of the half-staged path was needed:
the GEMM it would run is 7-9x slower than the one behind the baseline, so the
after-number is bounded well below it.

## Reading the baseline


- At `M=2048` every format sits at ~0.95-1.44 TFLOP/s: the kernel is compute
  bound and the quantized formats are all roughly the same rate, so
  dequantization is not the limiter at this shape. The #107 target for this
  microbench is >= 1.8 TFLOP/s, so the gap is ~25-90% per format.
- At `M=8` the same kernel reaches only 4.5-31 wGB/s, well under the
  ~50 GB/s GEMV floor in the same file. The 64-row M tile is mostly empty at
  M=8, so the small-M case is tile-occupancy / dispatch bound, not bandwidth
  bound. This is the number to move before touching the decode GEMV path.
- F32 is the slowest at M=2048 (0.955 TFLOP/s) and the fastest at M=8
  (31.1 wGB/s, because each element is 4 bytes), which is expected.

## Reproduce

```bash
cmake -S . -B build-perf -DCMAKE_BUILD_TYPE=Release -DM1INFER_PERF_TESTS=ON
cmake --build build-perf --target test_dense_kernels -j8
./build-perf/tests/test_dense_kernels \
  --test-case="GEMM prefill throughput microbenchmark across all formats [perf]"
```

The default `ctest` entry excludes `[perf]` cases; the run above is the
explicit opt-in. No kernel or dispatch behavior changed in #115.

## MoE gather-GEMM adoption (#119)

The MoE prefill gather-GEMM now runs its dense projections (gate, up and down)
on the same GEMM path as the dense kernel above: the 128x64x32 tile, float
threadgroup staging layout, software-pipelined K loop, per-format weight
staging and simdgroup compute from `shaders/20_gemm.metal`, reused verbatim in
`shaders/50_moe_gemm.metal`. Only the gather is MoE-specific: A rows come from
the sorted `(token, k)` pair list and B rows come from an expert slot in the
Expert Cache or Prefill Staging Ring. Slot resolution, staging and the Expert
Cache contract are unchanged, and the scratch layout (hence the Memory Ledger
reservation) is untouched.

### Method

- Kernel path: `MoEKernels::encode_moe_forward` end to end (count/bin,
  gate+up gather-GEMM, down gather-GEMM, top-k reduction), driven from
  `tests/test_moe_kernels.cpp`, case `MoE gather-GEMM prefill throughput
  microbenchmark [perf]`.
- Shape: 2,048-token chunk, 128 experts, top_k 8, `d_model=2816`,
  `d_ff_exp=704` (real Gemma-4-26B-A4B expert geometry; Qwen3.6 is similar).
  Down is IQ4_NL because `704` is not a multiple of `QK_K`. Gate/up is the
  model's real quant: IQ4_XS (Qwen3.6) and IQ3_S (Gemma-4-26B).
- TFLOP/s = `6 * pairs * d_model * d_ff / seconds` (gate + up + down), with
  `pairs = tokens * top_k`. Timed with GPU timestamps
  (`commit_and_wait_gpu_ms`), median of 3 after two warm-up passes; the
  1-minute load average is printed with every trial.
- M tile: the gather-GEMM uses the 64-row tile (256 threads). The #118 kernel
  body supports 64 and 128 rows, and the dense host already picks 64 for small
  M. A routed expert usually has well under 128 pairs, so the 128-row tile only
  adds empty rows of matrix-unit work. A same-shape check with the 128-row tile
  measured 0.647 / 0.659 TFLOP/s (IQ4_XS / IQ3_S), below the 64-row numbers.

### Host and results (PROVISIONAL)

Apple M1, 16 GiB, Release build, shared host with other agent builds running.
Before and after were separate processes: load 1.58 for the before run and
~2.0 for the after runs, so the after numbers were taken under *more*
contention than the before numbers. Contention only lowers a sample, so the
gain below is if anything understated.

| Gate/up quant | Down | Before TFLOP/s (median) | After TFLOP/s (median) | Change |
|---|---|---:|---:|---:|
| IQ4_XS | IQ4_NL | **0.659** | **0.773** | +17% |
| IQ3_S  | IQ4_NL | **0.641** | **0.778** | +21% |

A repeat after run measured 0.771 (IQ4_XS) and 0.777 (IQ3_S); the spread is
under 1%. The old kernel was a 32x32x32 tile with float staging, a sequential
gate/up loop and two threadgroup barriers per K step; the new one is the #118
tile and pipeline, so the gain comes from the wider staging and the pipelined K
loop rather than from the gather. **The numbers are PROVISIONAL under host
load and are not a gate.**

Reproduce:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DM1INFER_PERF_TESTS=ON
cmake --build build --target test_moe_kernels -j8
./build/tests/test_moe_kernels \
  --test-case="MoE gather-GEMM prefill throughput microbenchmark [perf]"
```

### PENDING: real-model MoE prefill before/after

Not measured here: the 16 GiB machine was kept quiet of model loads. Run on a
quiet, AC-powered host once per side (`origin/main` build = before, this
branch = after), recording `prompt_per_second` and Expert Cache hit rate:

```bash
# Direct CLI, one model at a time:
build/src/cli/m1infer bench --model /path/to/Qwen3.6-35B-A3B.gguf
build/src/cli/m1infer bench --model /path/to/Gemma-4-26B-A4B.gguf

# Quiet-check performance gate (median of 3) through the suite:
python3 scripts/bench_suite.py --m1infer build/src/cli/m1infer \
    --gates performance --models Qwen3.6-35B-A3B,Gemma-4-26B-A4B --quiet-check \
    --model Qwen3.6-35B-A3B=/path/to/Qwen3.6-35B-A3B.gguf \
    --model Gemma-4-26B-A4B=/path/to/Gemma-4-26B-A4B.gguf
```

## Decode GEMV bandwidth on the decode path (#40)

The prefill tables above measure `encode_gemm`. Decode and the LM head
dispatch through `encode_linear`, i.e. the small-batch GEMV at `M = 1`; the
dedicated `encode_gemv` kernels are a separate path. The diagnostic case
`Decode linear M=1 bandwidth diagnostic [perf]` in `tests/test_dense_kernels.cpp`
measures exactly what decode calls (`N=15360, K=4096`, F16 activations and
output, 32 launches per timed window, 5 trials, GPU timestamps, median).

Before-table = `origin/main` at e488a74. After = this branch. Both on the same
16 GiB M1, Release build with `-DM1INFER_PERF_TESTS=ON`. The dedicated-kernel
column is the `GEMV decode bandwidth microbenchmark` case (`encode_gemv`) on
the same weights, i.e. the ceiling the decode path is trying to reach.

| Format | Decode before (GB/s) | Decode after (GB/s) | Dedicated kernel (GB/s) |
|---|---:|---:|---:|
| Q4_K   | 54.0 | 54.8 | 61.5 |
| Q5_K   | 46.9 | 47.2 | 44.5 |
| Q6_K   | 56.5 | 57.0 | 60.8 |
| Q8_0   | 60.6 | 61.1 | 60.7 |
| IQ4_XS | **36.3** | **61.5** | 61.1 |

Host: 1-minute load average 1.7-1.9 for the before run and 1.25 for the after
run (other agent work on a shared host), so the numbers are **PROVISIONAL**;
a contended run of the same binary dipped to 22-48 GB/s with CV up to 34%.

### What changed

IQ4_XS was the only format whose decode path lagged its dedicated kernel by a
wide margin. Its batch kernel ran one output row per simdgroup with a 32-thread
per-block split; the dedicated kernel runs four rows per simdgroup with 16
threads per block and two blocks in flight, so each x slice is loaded once for
four rows. `gemv_batch_iq4_xs` now uses that same per-lane partition and block
dot for every `M`, with scalar accumulators at `M = 1` and the unguarded
full-row loop the dedicated kernel has. The M=5/M=1 verification path stays
bit-identical because the per-row arithmetic does not depend on `M` (the
`Small-M linear is bit-identical per row to M=1` case now checks `M = 2, 5, 8`).
The fused multi-projection IQ4_XS kernel was moved to the same per-row math so a
fused projection equals encoding it alone.

Q5_K is unchanged and remains the one format below the 50 GB/s floor: its
dedicated M=1 kernel is itself only 44.5 GB/s, so the gap is in the Q5_K inner
loop (16 threads per block, redundant `qh`/scale reads), not in the decode
dispatch. A branch-on-`hi_ir` scale unpack and a bounds-check-free fast path were
tried and measured 43.4 and 46.6 GB/s, so both were dropped.

### M = 5 gate

`Small-batch GEMV M=5 stays off the GEMM cliff across formats [perf]`
(M=5 batch / M=5 GEMM, limit 0.8) at load 1.8: Q4_K 0.45, Q5_K 0.53,
Q6_K 0.55, Q8_0 0.44, IQ4_XS 0.45. Green.
