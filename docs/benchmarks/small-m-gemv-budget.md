# Small-M GEMV budget: weight reuse vs FMA/issue throughput (#194)

Child of spec #48. This note is the required "budget first" step for #194: it
prices the M>1 decode path against the M1 GPU's memory bandwidth and arithmetic
throughput **before** choosing a kernel design, and it records the prototype the
budget selected and what it measured.

The question is not "can a batched GEMV be faster than M separate passes" - it
already is, because the weight matrix is read once per pass regardless of M.
The question is **where the next factor has to come from**: more weight reuse
(cheap if bandwidth-bound), fewer instructions per MAC (cheap if issue-bound),
or not verifying so many rows.

## Method

- Kernel path: `DenseKernels::encode_linear`, i.e. the small-batch GEMV that
  decode, the LM head and MTP verification all dispatch through
  (`shaders/15_gemv_batch.metal`).
- Shape: `N=15360, K=4096`, F16 activations, 32 launches per timed window,
  5 trials, GPU timestamps, median. Same harness as the
  `Decode linear small-M bandwidth diagnostic [perf]` case, extended here to
  `M = 1..8` (the whole small-batch range the kernel serves).
- Host: Apple M1, 16 GiB, Release build, `-DM1INFER_PERF_TESTS=ON`. The host
  was shared with other agent builds (1-minute load ~1.5-1.8), so absolute
  numbers are **PROVISIONAL**; the per-token ratios are stable (CV < 1% for the
  K-quant rows).

## Hardware budget

| Quantity | M1 value | Source |
|---|---:|---|
| Unified-memory (DRAM) bandwidth | ~68.25 GB/s | host spec; the GEMV microbench tops out at 54-61 GB/s |
| FP32 FMA lanes | 1024 (8 cores x 128) | 8-core M1 GPU |
| FP32 FMA peak | ~1.3 TFMA/s (2.6 TFLOP/s) | lanes x clock |
| Raw matrix-unit peak (upper bound) | 3.52 TFLOP/s | `gemm-throughput.md`, wide error bar |

The raw FMA peak is far above anything these kernels reach, so "FMA peak" is
not the useful ceiling. What matters is the **achieved MAC rate** of the
dequant + dot instruction mix, which is what the measurements below expose.

## Measured M=1..8 curve (weight bandwidth, GB/s)

`N=15360, K=4096`, `type` is `QuantType` (Q8_0=2, Q4_K=3, Q5_K=4, Q6_K=5,
IQ4_XS=6). Before = `origin/main` (d31cf73). After = this branch.

| Format | M=1 | M=2 | M=3 | M=4 | M=5 | M=6 | M=8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4_K before   | 54.1 | 28.3 | 19.3 | 14.2 | 11.4 | 9.4 | 7.0 |
| **Q4_K after**| 54.7 | **37.5** | **30.3** | **25.2** | **21.5** | 9.1 | 6.8 |
| Q5_K before   | 46.9 | 24.6 | 20.0 | 16.7 | 14.3 | 12.0 | 9.0 |
| Q6_K before   | 56.3 | 27.8 | 20.6 | 16.5 | 13.5 | 12.2 | 9.4 |
| Q8_0 before   | 60.7 | 49.2 | 34.2 | 28.4 | 24.4 | 21.6 | 17.8 |
| IQ4_XS before | 58.3 | 24.3 | 18.6 | 14.3 | 11.3 | 9.2 | 6.7 |

Weight bandwidth alone is misleading because it divides by the same weight
bytes at every M. The quantity that decides whether reuse can win is the
**per-token speedup** over M=1, `M * BW(M) / BW(1)`: 1.0 means a batched token
costs exactly as much as a decoded one (no amortization), > 1 means reuse pays.

| Format | M=2 | M=3 | M=4 | M=5 | M=6 | M=8 |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K before   | 1.05 | 1.07 | 1.05 | 1.06 | 1.04 | 1.04 |
| **Q4_K after**| **1.37** | **1.66** | **1.86** | **1.97** | - | - |
| Q5_K before   | 1.05 | 1.28 | 1.42 | 1.52 | 1.53 | 1.54 |
| Q6_K before   | 0.99 | 1.10 | 1.17 | 1.20 | 1.29 | 1.33 |
| Q8_0 before   | 1.62 | 1.69 | 1.87 | 2.01 | 2.14 | 2.35 |
| IQ4_XS before | 0.84 | 0.96 | 0.98 | 0.97 | 0.95 | 0.93 |

## Reading the budget

**Required MAC rate to stay bandwidth-bound at M.** If the pass were limited
only by DRAM, its weight rate would be the DRAM bandwidth and it would do
`DRAM_BW / bytes_per_weight * M` MAC/s. `bytes_per_weight`: Q4_K 0.5625,
Q5_K 0.6875, Q6_K 0.8203, Q8_0 1.0625.

| Format | MAC/s at M=1 | M=3 | M=5 | M=8 |
|---|---:|---:|---:|---:|
| Q4_K  | 121 | 364 | 607 | 971 |
| Q5_K  | 99  | 298 | 497 | 795 |
| Q6_K  | 84  | 251 | 418 | 669 |
| Q8_0  | 64  | 193 | 321 | 514 |

**Achieved MAC rate** (`BW(M)/bytes_per_weight * M`), the real ceiling:

| Format | best measured | at M | note |
|---|---:|---:|---|
| Q4_K before | ~102 GMAC/s | 5 | flat from M=1 |
| **Q4_K after** | **~191 GMAC/s** | 5 | 1-row mapping, contraction pinned |
| Q5_K | ~104 GMAC/s | 5-8 | flat |
| Q6_K | ~86 GMAC/s | 5 | rises slowly to 109 at M=8 |
| Q8_0 | ~116 GMAC/s | 8 | best amortization |
| IQ4_XS | ~100 GMAC/s | 1-5 | does not improve with M |

**The crossover.** A pass stays bandwidth-bound only while
`M <= achieved_MAC_rate / (DRAM_BW / bytes_per_weight)`:

| Format | crossover M |
|---|---:|
| Q4_K (after) | ~1.6 |
| Q5_K | ~1.1 |
| Q6_K | ~1.0 |
| Q8_0 | ~1.8 |
| IQ4_XS | ~0.9 |

So for every K-quant format the pass stops being bandwidth-bound at **M = 2**.
Above that, weight traffic is no longer the cost: the kernel is limited by the
instruction stream that turns each weight into M multiply-accumulates. The raw
FMA peak is ~1.3 TFMA/s, an order of magnitude above the ~100-190 GMAC/s
achieved, so the limit is not FMA throughput itself but the ~2-3 ALU
instructions (unpack, convert, x-load, scale) that currently accompany each
MAC. A bandwidth-bound M=5 Q4_K pass would need ~607 GMAC/s; at the current
instruction mix that is at or above the GPU's FP32 issue rate, which is the
"bandwidth-bound M=5 exceeds the FMA throughput" statement in the ticket,
made quantitative.

**Which formats can win.** Only Q8_0 (trivial dequant, ~2x) has a crossover
worth exploiting with pure reuse. The K-quants are already at their issue
ceiling by M=2, so more reuse (more rows per weight load) cannot help; the win
must come from *fewer instructions per MAC* or from a different structure that
raises the achieved MAC rate.

## Prototype selected by the budget

The budget says: do not chase bandwidth, chase the achieved MAC rate. The data
also showed an inversion: the two formats routed through the **4-rows-per-
simdgroup** mapping (Q4_K and IQ4_XS) barely amortize (1.05x, 0.97x), while the
formats on the **1-row-per-simdgroup** mapping (Q5_K, Q6_K, Q8_0) amortize
better (1.52x, 1.20x, 2.01x). The 4-row mapping shares x loads across rows, but
at M > 1 it also carries four rows' worth of M token accumulators in registers,
and it measured at the bottom of the MAC-rate table.

Prototype: route Q4_K's verification range (M = 2..5) through the 1-row
mapping used by Q5_K/Q6_K, keeping the exact same per-row block partition and
helper so the result stays bit-identical to M = 1. FMA contraction is pinned
off in that kernel so the two mappings emit the same multiply/add sequence
(the alternative was bit-identical only for F16 output, where rounding hid the
difference).

Result (`N=15360, K=4096`): Q4_K M=5 **11.4 -> 21.5 GB/s**, per-token speedup
**1.06x -> 1.97x**, achieved MAC rate **~102 -> ~191 GMAC/s**. M=2..4 improve
1.37x/1.66x/1.86x. The M=5-vs-GEMM gate (#164) moves from 0.45 to 0.27 for
Q4_K. M=6..8 keep the 4-row mapping (at M=8 the 1-row codegen did not stay
bit-identical, and the bit-exact guarantee is a hard requirement); they are
outside the MTP verification range.

## What this does not fix

- Q5_K/Q6_K (Gemma-4-12b + MTP) are already on the 1-row mapping and are at
  ~1.5x / ~1.2x per token; the budget says no further reuse win is available
  for them without reducing instructions per MAC. MTP on Gemma stays
  break-even until either a cheaper M>1 kernel or higher draft acceptance
  exists.
- IQ4_XS is the worst (0.93-0.98x): it is still on the 4-row mapping at M > 1
  and is the obvious next candidate for the same 1-row treatment, but it was
  not prototyped here.
- These are kernel microbenchmarks. No end-to-end model tok/s is claimed for
  the Q4_K change in this note; the M=1 decode path (plain Qwen3.5-4B decode)
  is unchanged by construction, since the new mapping only runs at M > 1.

## Reproduce

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DM1INFER_PERF_TESTS=ON
cmake --build build --target test_dense_kernels -j8
./build/tests/test_dense_kernels \
  --test-case="Decode linear small-M bandwidth diagnostic [perf]"
./build/tests/test_dense_kernels \
  --test-case="Small-batch GEMV M=5 stays off the GEMM cliff across formats [perf]"
./build/tests/test_dense_kernels \
  --test-case="Small-M linear is bit-identical per row to M=1"
```

## Instruction-per-MAC pass (#194, second attempt)

The first pass concluded that above M=2 the K-quant GEMV is no longer
bandwidth-bound and that the only remaining lever is *fewer ALU ops per MAC*.
This pass tested that conclusion directly: it counted the per-MAC instruction
mix, then tried three concrete reductions on Q5_K (the worst-amortizing MTP
format) and kept only what measured a win. **None did; every kernel change was
reverted.** The measurements are recorded here so the next attempt does not
repeat them.

Host: Apple M1, 16 GiB, Release build, `-DM1INFER_PERF_TESTS=ON`,
`N=15360, K=4096`. The host was shared with other agents (1-minute load
3-9 during this pass), so absolute GB/s are **PROVISIONAL**; the per-token
ratio `M * BW(M) / BW(1)` and same-process A/B comparisons are what the
conclusions rest on.

### Ops/MAC by format (M > 1 path)

Approximate scalar ALU instructions per lane per 256-element block at M=5,
split by class. Counts are hand-derived from `shaders/15_gemv_batch.metal`
(loads are not counted as ALU). "MACs/lane/block" is the work the dot covers.

| Format | MACs/lane/block | FMA (dot) | x loads | x -> float + sums | scale apply | block unpack (int) | ~ops/MAC | measured GMAC/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0   | 8  | 8  | 2 | 8 + 1  | 1 | ~5  | ~2.4 | ~116 |
| Q6_K   | 16 | 16 | 4 | 16 + 0 | 8 | ~36 | ~3.1 | ~85  |
| Q4_K   | 32 | 32 | 8 | 32 + 14| ~6 | ~47 | ~3.1 | ~191 |
| Q5_K   | 16 | 16 | 4 | 16 + 14| 9 | ~30 | ~3.9 | ~105 |
| IQ4_XS | 16 | 16 | 4 | 4 (shared x4 rows) | 4 | ~40 (table lookups) | ~3.5 | ~100 |

Q5_K has the highest ops/MAC: its block carries only 16 MACs per lane while
paying the same scale-unpack and x-conversion as a 32-MAC Q4_K block. But the
last column shows the table does **not** predict throughput: Q4_K and Q6_K have
the same ops/MAC and differ 2.2x in GMAC/s. The ops/MAC model is therefore not
the limiter, which the experiments below confirm.

### Experiment 1 - fold scale/offset and x-sums into per-block weight vectors

For each block, precompute `Qlo = (d*sc)*q_lo - (dmin*m)` (and the three
siblings), so each token is four plain dots with no x-sum and no per-token
scale apply. This removes ~40% of the per-token ALU for Q5_K.

Result: Q5_K per-token speedup at M=5 **1.53 -> 1.57 (+2.5%)**, consistent
across M=2..5. It changes the floating-point association, so it is not
bit-identical to M=1 and would need the same restructure in the M=1 path; a
2.5% gain does not justify that. Reverted.

### Experiment 2 - two rows per simdgroup to share x loads

Stubbing the four activation loads out of the Q5_K dot (timing-only, results
invalid) cut the M=5 time by ~2.9x, so activation loads looked like the cost.
A two-rows-per-simdgroup mapping halves them while keeping only 2x (not 4x)
the accumulators of the 4-row mapping that previously spilled. It reuses the
exact per-row expression, so it stayed **bit-identical** (the
`Small-M linear is bit-identical per row to M=1` case passed, 168/168).

Result: Q5_K M=5 **14.39 -> 14.56 GB/s** in the full sweep (within run-to-run
noise; the gate run showed a one-off ~11%). Not a reproducible win.
Reverted.

### Experiment 3 - stage x in threadgroup memory

Stage the pair of x blocks once per threadgroup into threadgroup memory
(shared by the four row-simdgroups), then read the dot operands from there.
Same arithmetic, so bit-identical by construction.

Result: Q5_K M=5 **14.39 -> 13.33 GB/s** (worse). The staging stores, the
two barriers per block pair and the extra threadgroup traffic cost more than
the saved global reads. Reverted.

### Reading the result

The activation-load probe overstated the opportunity: removing the loads
also removes their dependency chain and lets the compiler reorder the loop.
Halving them (2 rows) or sharing them (threadgroup) does not reproduce the
gain. Combined with experiment 1, neither the ALU count nor the x-load count
is a lever the compiler is not already exploiting. The K-quant small-M GEMV is
at its practical ceiling for this kernel shape (~100-190 GMAC/s), and closing
the remaining MTP gap needs a different structure (matrix-unit arithmetic, or
fewer verified rows) rather than a cheaper scalar inner loop.
