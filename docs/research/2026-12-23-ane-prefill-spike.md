# ANE heterogeneous prefill spike (#214)

**Spec:** #199 · **Ticket:** #214 · **Date:** 2026-12-23
**Machine:** Apple M1 Mac mini (8-core GPU, 16-core ANE), 16 GB unified memory,
macOS 26.6.2, AC power, no low-power mode.
**Branch:** `ticket/214-ane-prefill-spike` off `integration/spec-199-work`
(`b3b71cd`).
**Model:** `Qwen3.5-4B-UD-Q4_K_XL.gguf` (dense hybrid, 32 layers = 24
GatedDeltaNet + 8 full-attention, `d_model` 2560, `d_ff` 9216, 16 Q / 4 KV
heads, GDN 16 K / 32 V heads, `d_head` 128).

**Verdict: KEEP.** The ANE executes the model's projection GEMMs at
**4.4-5.1 TFLOP/s** (the matmul ops are placed on `MLNeuralEngineComputeDevice`,
not CPU/GPU), against the ~1.0-1.4 TFLOP/s the Metal prefill path delivers. A
projection from the measured per-layer ANE times puts 1024-token prefill at
**~2.3 s vs 7.62 s today (3.3x)**; even at half the measured ANE throughput it
is **2.1x**, well over the 1.3x bar. The end-to-end prototype is not complete:
this spike proves the ANE can run the math and prototypes the seam plumbing,
but the weight-conversion/memory work remains (see *What is not done*).

## Toolchain

`coremltools` is not present in the repo's environment (Python 3.15 from
Homebrew). A 3.15 install imports but cannot compile or run models - the native
`libcoremlpython` is missing:

```
ModuleNotFoundError: No module named 'coremltools.libcoremlpython'
```

The working path (used for every number below) is a Python 3.12 environment
fetched with `uv`:

```bash
uv python install 3.12
uv venv --python 3.12 /tmp/ane-spike
uv pip install --python /tmp/ane-spike/bin/python coremltools numpy
```

`coremltools 9.0` + `numpy 2.5.5`; CoreML.framework is the system framework
(no Xcode/MetalToolchain needed for the ANE path). `anefusion` is not installed
and was not needed. `xcrun coremlcompiler` is not available with Command Line
Tools only, but CoreML compiles `.mlpackage` at load time.

## Method

`scripts/ane_prefill_probe.py` builds MIL matmul graphs with the model's real
per-layer shapes and random fp16 constant weights (throughput depends on shapes,
not values), converts them with `compute_units=CPU_AND_NE`, and times
`MLModel.predict` (median of 7, 3 warmups). The Core ML compute plan for the
converted graph reports every matmul's preferred device as
`MLNeuralEngineComputeDevice` (13 ops ANE, 2 CPU casts for a GDN layer). The
same graphs run with `CPU_ONLY` as a control.

Load average during the runs was **1.5-2.5** (other agents active), so these
runs are **contended**; ANE and CPU numbers move together, and the ANE/CPU
ratio is the stable quantity. No thermal or performance warning was recorded
(`pmset -g therm`).

## Measured ANE throughput

Single fp16 matmul `(M, 2560) x (2560, N)`:

| M | N | ANE+CPU ms | ANE TFLOP/s | CPU-only TFLOP/s |
| ---: | ---: | ---: | ---: | ---: |
| 2048 | 9216 | 25.02 | 3.86 | 2.17 |
| 1024 | 9216 | 11.79 | 4.10 | 2.20 |
| 1024 | 4096 | 5.96 | 3.60 | 2.02 |
| 1024 | 2560 | 4.48 | 2.99 | 2.08 |
| 512 | 9216 | 6.47 | 3.73 | 2.13 |
| 256 | 9216 | 2.93 | 4.13 | 2.13 |
| 128 | 9216 | 1.74 | 3.46 | 1.99 |
| 64 | 9216 | 1.28 | 2.36 | 1.69 |

Full per-layer GEMM chains (every projection plus the SwiGLU elementwise ops,
the shapes the runner actually issues):

| M | layer | ANE ms | ANE TFLOP/s | CPU ms | CPU TFLOP/s | 32 layers on ANE |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1024 | GDN | 45.8 | 5.05 | 85.6 | 2.70 | 1.47 s |
| 1024 | attention | 46.3 | 4.40 | 95.9 | 2.13 | 1.48 s |
| 2048 | GDN | 87.8 | 5.26 | 222.7 | 2.08 | 2.81 s |
| 2048 | attention | 91.0 | 4.49 | 251.0 | 1.63 | 2.91 s |

The ANE chain is **1.9-2.8x** the CPU (AMX) path and **3.4-3.9x** the Metal
prefill path's effective TFLOP/s (the #213 bucket measured ~1.3 TFLOP/s for the
whole prefill; at 1024 tokens, 7.62 s for ~9.8 TFLOP is ~1.3 TFLOP/s).

## Baseline and projected prefill delta

Baseline on this branch, 1024-token prompt, 8 generated tokens, median of 3
(load 2.46, contended):

```
prefill_ms = 7619 / 7650 / 7594   -> 134.2 tok/s
decode      ~9.5 tok/s
```

Projection (`M = 1024`, using the measured layer times above):

| term | value | source |
| --- | ---: | --- |
| ANE GEMM: 24 GDN x 45.8 ms + 8 attn x 46.3 ms | 1.47 s | measured |
| GPU non-GEMM (GDN scan, attention core, norms, sampling) | 0.76 s | ~10% of 7.62 s (#213 attribution: GDN kernel ~9%) |
| ANE<->GPU handoff / serialization, +5% | 0.07 s | assumed |
| **projected prefill** | **2.30 s** | **3.3x** |

Sensitivity (Amdahl on the GEMM fraction), if the ANE only reaches a fraction
of the measured layer throughput because of weight streaming, contention, or
pipeline bubbles:

| ANE efficiency vs measured | projected prefill | speedup |
| ---: | ---: | ---: |
| 100% | 2.30 s | 3.3x |
| 50% | 3.70 s | 2.1x |
| 25% | 6.64 s | 1.15x |

The 1.3x bar holds down to ~30% of the measured ANE throughput. The measured
number is a real CoreML graph at the real shapes with the matmuls on the ANE,
so 50% is a deliberately pessimistic floor and 100% is the optimistic case.

## What the prototype covers

- **Static-shape bucketing** (`core/ane_prefill.hpp`): `AneShapeBuckets` maps a
  chunk length to the smallest compiled capacity (default
  `{64,128,256,512,1024,2048}`), with padding accounting and a largest-fitting
  query. `AnePrefillConfig` reads `M1INFER_ANE_PREFILL` (default off) and
  `M1INFER_ANE_BUCKETS`. Wired into `Qwen35RunnerOptions` behind the
  `PrefillRunner` seam: when enabled, full chunks are snapped to a compiled
  bucket. With the flag on (`M1INFER_ANE_BUCKETS=512,1024`) the 1024-token run
  produced the identical token in the identical time (chunk size is invariant).
- **Zero-copy IOSurface handoff** (`metal/ane_shared_surface.hpp`): one
  IOSurface-backed allocation exposed simultaneously as an `MTLBuffer` (GPU)
  and an `MLMultiArray` (CoreML/ANE, via `initWithPixelBuffer:shape:`). The unit
  test writes through each view and reads through the other, so it can only
  pass if no copy exists between them.
- **ANE throughput evidence**: the probe above, with device placement from the
  compute plan.

## What is not done

- **No end-to-end ANE prefill.** The ANE executor is not wired into
  `run_layer_stage`; the C++ side is the bucketing + handoff plumbing, and the
  ANE compute is measured out-of-process in the probe.
- **Weight conversion.** The runner's Q4_K weights are not converted to ANE
  fp16/palettized CoreML. This is the main remaining work and the main risk:
  ~7 GB fp16 (or ~1.8 GB at 4-bit palettized) of weights plus KV cache must fit
  in 16 GB, and 32 layer models must be compiled once (a per-shape compile cost
  cached on disk after the first run).
- **GDN cannot run on the ANE.** The sequential recurrence needs dynamic,
  chunk-to-chunk state; it stays on the GPU, so a real implementation alternates
  GPU (GDN/attention core) and ANE (projections) per layer. The projection above
  assumes that handoff is pipelined and cheap (~0.2 ms per boundary); it was not
  measured.
- **Palettization accuracy** (4-bit weights on the ANE) is not checked against
  the GPU reference.

## Recommendation

Keep the spike. The ANE is real, reachable from CoreML on this machine, and
measurably 3-4x the current GEMM throughput; the projected speedup clears 1.3x
by a wide margin. The next ticket should convert one GDN layer's projections to
a palettized CoreML model, run it on ANE in `run_layer_stage` behind the flag,
and measure the end-to-end delta. The spike's own bar cannot be confirmed
without that integration, which is larger than this timebox.

## Reproduce

```bash
# Toolchain
uv python install 3.12
uv venv --python 3.12 /tmp/ane-spike
uv pip install --python /tmp/ane-spike/bin/python coremltools numpy

# ANE throughput (per-layer chains and the sensitivity table)
/tmp/ane-spike/bin/python scripts/ane_prefill_probe.py

# Baseline prefill
BIN=<build>/src/cli/m1infer
$BIN bench --model /Users/justin/models/gguf/Qwen3.5-4B-UD-Q4_K_XL.gguf \
    --prompt-tokens 1024 --max-tokens 8 --temperature 0

# Prototype tests
ctest --test-dir <build> -R "test_ane_prefill|test_ane_shared_surface"
```
