# Apple M1 (16 GB) Prefill Compute & Bandwidth Ceilings

**Research Ticket:** [jdestef90/inference-engine#3](https://github.com/jdestef90/inference-engine/issues/3)  
**Target Hardware:** Base Apple M1 (8-core GPU / `MTLGPUFamily.apple7`, 16-core ANE, 4P+4E CPU with shared P-cluster AMX, 16 GB LPDDR4X-4266 unified memory @ ~68.25 GB/s, macOS 26 / Metal 4).

---

## Executive Summary & Verdict

> **Neither the M1 GPU alone nor CPU AMX alone has ≥2× prefill headroom over current Metal baselines (`~118 tok/s` / `~1.65 TFLOPS` on Llama 7B `pp512`). Only the Apple Neural Engine (~5.5 TFLOPS FP16 peak) — and specifically heterogeneous concurrent execution across ANE + GPU (+ AMX) — has the raw compute headroom to deliver ≥2× faster prefill on base M1 16 GB.**

| Hardware Unit | Theoretical Peak (FP32 / FP16) | Practical GEMM / Prefill Ceiling | Current Baseline (`llama.cpp` 7B `pp512`) | Headroom vs. `1.65 TFLOPS` | Can Alone Hit ≥2× (`≥3.3 TFLOPS`)? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **8-core GPU (`apple7`)** | **2.62 TFLOPS** FP32 / **2.62 TFLOPS** FP16 | **~2.09 TFLOPS** (`simdgroup_matrix`, ~80% ALU) | **~1.65 TFLOPS** (`117.96 tok/s` Q4_0) | **~1.27×** practical (**1.59×** theoretical) | **No** — physically capped at 2.62 TFLOPS |
| **16-core ANE** | **~5.5 TFLOPS** FP16 (marketed **11 TOPS** INT8) | **~2.0–3.5 TFLOPS** (chunked, static shapes) | Not used in `llama.cpp` / `MLX` | **~1.2×–2.1×** (up to **3.3×** theoretical) | **Borderline** alone; requires >60% ANE utilization |
| **CPU AMX (P-cluster)** | **~1.64 TFLOPS** FP32 / ~2.0–3.2 TFLOPS FP16 | **~1.5–2.0 TFLOPS** (`cblas_sgemm` FP32) | Not competitive standalone vs GPU | **≤1.2×** | **No** — private ISA, FP32 public BLAS |
| **Combined ANE + GPU (+ AMX)** | **~8.1 TFLOPS** FP16 (ANE+GPU) / **~9.8+ TFLOPS** (+AMX) | **~4.5–6.0 TFLOPS** (pipeline / layer split) | — | **~2.7×–3.6×** | **Yes** — only viable path to ≥2× prefill |

*Roofline check:* Base M1's ridge point is `2,617 GFLOPS / 68.25 GB/s = 38.3 FLOPs/byte` (GPU) and `5,500 / 68.25 = 80.6 FLOPs/byte` (ANE). For `S ≥ 512` prefill, 7B dense GEMMs have arithmetic intensity well above `200–400 FLOPs/byte` (with FP16 activations and 4-bit/8-bit/FP16 weights), confirming prefill is **compute-bound, not memory-bandwidth-bound** — which is why `llama.cpp` `pp512` scales linearly with GPU cores across M1 (8c: `117.96 t/s`) → M1 Pro (16c: `266.25 t/s`) → M1 Max (32c: `530.06 t/s`) → M1 Ultra (64c: `1030.04 t/s`) ([llama.cpp #4167](https://github.com/ggml-org/llama.cpp/discussions/4167)).

---

## 1. Base M1 Silicon Architecture & Roofline Numbers

- **Unified Memory:** 16 GB LPDDR4X-4266 on a 128-bit bus = **68.25 GB/s** peak bandwidth ([Apple M1 Newsroom](https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/), [llama.cpp #4167](https://github.com/ggml-org/llama.cpp/discussions/4167)).
- **8-core GPU (`MTLGPUFamily.apple7`):** 8 cores @ `1.278 GHz`. Crucially, unlike A14 (which had 128 FP32 vs 256 FP16 OPs/core-cycle), Apple doubled FP32 ALU throughput on M1 so **both FP32 and FP16 run at 256 OPs/core-cycle = 2.617 TFLOPS** ([philipturner/metal-benchmarks](https://github.com/philipturner/metal-benchmarks)). Claims of "5.2 TFLOPS FP16" on base M1 are erroneous extrapolations from A14/2:1 ratios.
- **16-core ANE:** Marketed at **11 TOPS** ([Apple M1 Newsroom](https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/)). Reverse-engineering of Apple's ANE ([maderix/ANE](https://github.com/maderix/ANE)) shows the ANE is natively an **FP16** compute engine (dequantizing INT8 weights to FP16 internally) and Apple's marketed INT8 TOPS equals `2 × FP16 TFLOPS`, giving M1 ANE a **~5.5 TFLOPS FP16** compute ceiling.
- **CPU (4P Firestorm + 4E Icestorm) + AMX:** One shared undocumented AMX coprocessor on the P-core cluster (`16×16` FP32 or `32×32` FP16 outer-product grid; [corsix/amx](https://github.com/corsix/amx)).

---

## 2. Metal / Metal 4 / MPS / MPSGraph (GPU Path)

### FP16 / BF16 GEMM Ceilings
- **No Dedicated Tensor Cores on `apple7`:** On M1, `simdgroup_matrix` (`simdgroup_half8x8`, `simdgroup_float8x8`) does not target separate matrix silicon; it lowers to standard ALU FMA instructions with register/shuffle optimization ([philipturner/metal-benchmarks](https://github.com/philipturner/metal-benchmarks)).
- **Practical GEMM Ceiling:** `metal-benchmarks` measures `Matrix FFMA16 = 102.5` and `Matrix FFMA32 = 101.7` OPs/core-cycle (out of 128 FMA/cycle max), yielding **~2.09 TFLOPS** (~80% of 2.617 TFLOPS). Both `MPSMatrixMultiplication` and hand-tuned custom Metal kernels (MLX `steel` GEMM, `llama.cpp` `mul_mm`) hit this same ~2.0–2.1 TFLOPS physical wall.
- **`bfloat16` Trap on M1:** While `MTLDataType.bfloat` / `MTLTensorDataTypeBFloat16` exist in the MSL/Metal type system ([MTLTensor.h](https://developer.apple.com/documentation/metal/mtltensor), [Metal Feature Set Tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)), `apple7` lacks native hardware `bfloat16` ALU arithmetic (introduced in `apple9`/M3). Using `bfloat16` weights on M1 forces software conversion/emulation, cutting prefill speed relative to native `float16`.

### Metal 4 & `MetalPerformancePrimitives` (`mpp::tensor_ops`) on macOS 26
- **API Availability:** Observed directly in the local macOS 26.6.2 SDK (`MacOSX.sdk`): `MTLTensor`, `MTL4MachineLearningCommandEncoder`, and `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`) are `API_AVAILABLE(macos(26.0))` and support `MTLGPUFamily.apple7` (M1) as the baseline Metal 4 floor ([MTL4MachineLearningCommandEncoder](https://developer.apple.com/documentation/metal/mtl4machinelearningcommandencoder), [Metal Overview](https://developer.apple.com/metal/)).
- **Capabilities vs. Hardware Reality on M1:** `MPPTensorOpsMatMul2d.h` supports mixed-type matmuls including `half * int4b_format -> half/float`, `half * uint4b_format -> half/float`, and `int8_t`/`bfloat`. `MTL4MachineLearningCommandEncoder` eliminates CPU–GPU sync overhead by dispatching converted Core ML `.mtlpackage` networks inline on the GPU command timeline. **However**, on M1 (`apple7`), `mpp::tensor_ops::matmul2d` still executes on the same 8-core GPU ALUs capped at **2.617 TFLOPS** (unlike M5/`apple11` GPUs with dedicated per-core Neural Accelerators). Metal 4 improves pipeline ergonomics and sync latency, **not** the 2.617 TFLOPS M1 GPU ceiling.

### FlashAttention & On-the-Fly Quantized Weight Dequantization
- **FlashAttention (`steel_attention` / `llama.cpp` `flash_attn`):** Tiling $QK^TV$ into the M1 GPU's **~60 KB/core threadgroup memory** ([philipturner/metal-benchmarks](https://github.com/philipturner/metal-benchmarks), [ml-explore/mlx](https://github.com/ml-explore/mlx)) avoids $O(S^2)$ HBM writes, preventing memory-bandwidth collapse and OOM on 16 GB RAM at long context (`S ≥ 2048`). At `S = 512`, linear projections dominate FLOPs, so FlashAttention is necessary for scaling rather than a 2× speedup on short prompts.
- **On-the-Fly Quantized Dequantization (`Q4_0`, `Q4_K_M`, MLX 4-bit):** During compute-bound prefill, unpacking 4-bit/8-bit weights into FP16/FP32 in registers adds shift/mask/scale-FMA instructions that compete for the *same* 2.617 TFLOPS ALU pipeline. Empirically, `llama.cpp` M1 Pro (14c) `pp512` is **slower** in `Q4_0` (`232.55 t/s`) than `F16` (`262.65 t/s`), and base M1 (8c) hits `117.96 t/s` (`Q4_0`) vs `117.25 t/s` (`Q8_0`) ([llama.cpp #4167](https://github.com/ggml-org/llama.cpp/discussions/4167)). Tighter custom dequantization kernels can close the gap toward ~2.09 TFLOPS (~149 t/s on 7B), which is **~1.26×**, nowhere near ≥2×.

---

## 3. Apple Neural Engine (CoreML & Private ANE Paths)

- **Throughput:** **~5.5 TFLOPS FP16** theoretical peak (`11 TOPS` marketed). This is **2.1×** the M1 GPU's theoretical peak and **3.3×** `llama.cpp`'s 1.65 TFLOPS practical GPU prefill.
- **Weight Quantization on M1 ANE:** Via `coremltools` ([apple/coremltools](https://github.com/apple/coremltools)), INT4/INT8/palettized weights are supported on ANE, **but M1 ANE computes in FP16**: weights are dequantized on-the-fly to FP16, saving RAM/bandwidth (critical for fitting 7B models in 16 GB alongside KV cache) without doubling compute throughput ([maderix/ANE](https://github.com/maderix/ANE)).
- **Dynamic Sequence Length Constraints:** The ANE compiler requires **static tensor shapes**, **4D channels-first `(B, C, 1, S)` layouts**, and tiling to fit its **~32 MB on-chip SRAM** ([Deploying Transformers on the ANE](https://machinelearning.apple.com/research/neural-engine-transformers), [apple/ml-ane-transformers](https://github.com/apple/ml-ane-transformers)). Variable prompt lengths require `ct.EnumeratedShapes` buckets (e.g., `[64, 128, 256, 512]`) with padding + causal masks, or fixed-chunk sequential prefill.
- **Compilation & Memory Transfer Overhead:**
  - CoreML / `_ANECompiler` bakes weights into compiled binaries (seconds of first-run compile latency; disk-cached per static shape/bucket; private `_ANEClient` paths also hit a ~119-compile-per-process limit documented in [maderix/ANE](https://github.com/maderix/ANE)).
  - Host/GPU ↔ ANE handoff can be zero-copy via `IOSurface`-backed buffers when properly aligned, otherwise incurring copy/layout-conversion overhead.
  - **16 GB Constraint:** Monolithic FP16 7B models (~14 GB) cannot fit in 16 GB RAM with macOS + ANE workspace + KV cache; **4-bit/palettized weight compression** (~3.5–4 GB) or chunked/layer-split execution is mandatory.

---

## 4. CPU AMX / Accelerate (Hybrid Prefill Viability)

- **Throughput & Access:** Publicly accessed via `Accelerate.framework` (`cblas_sgemm`, `BNNS`; [Apple BLAS](https://developer.apple.com/documentation/accelerate/blas)). Private reverse-engineered ISA ([corsix/amx](https://github.com/corsix/amx)) exposes `fma32` (`~1.64 TFLOPS` FP32) and `fma16` (`~2.0–3.2 TFLOPS` practical FP16 on M1's single P-core AMX unit).
- **Bottlenecks:**
  1. `cblas_sgemm` is FP32-only (requiring dequantization/upcast to FP32).
  2. Raw AMX ISA is undocumented, unsupported by Apple, and subject to change across macOS updates.
  3. Standalone AMX (~1.6–2.0 TFLOPS practical) is **no faster** than the M1 GPU (`~1.65–2.09 TFLOPS`).
- **Hybrid Viability:** Viable **only as a secondary co-processor** (e.g., running select layers or non-ANE ops concurrently with ANE/GPU in a pipelined schedule, contributing ~1.5 TFLOPS without saturating the 68.25 GB/s bus).

---

## 5. Toolchain Requirements (Xcode Metal Compiler vs. Runtime Compilation)

- **AOT Compilation (`xcrun metal` / `.metallib`):** Starting in **Xcode 26**, the Metal Toolchain is no longer bundled in Xcode by default and requires a separate download (`xcodebuild -downloadComponent MetalToolchain`). On a macOS 26 system with only Command Line Tools (`/Library/Developer/CommandLineTools`), the macOS 26 SDK headers (`Metal`, `MetalPerformancePrimitives`, `CoreML`, `Accelerate`) are present, **but `xcrun --find metal` fails** until `MetalToolchain` is installed.
- **Runtime Shader Compilation (`MTLDevice.makeLibrary(source:options:)` / `MTL4Compiler`):** Built into `Metal.framework` at runtime on every macOS 26 installation with **no Xcode or `MetalToolchain` requirement** ([MTLDevice.makeLibrary(source:options:)](https://developer.apple.com/documentation/metal/mtldevice/makelibrary(source:options:))). This is the standard path used by `llama.cpp` and `MLX` for portable, zero-toolchain deployment, with pipeline binaries cached after first compile.

---

## 6. Conclusion: Where ≥2× Prefill Headroom Exists

1. **GPU-only (`Metal` / `Metal 4` / `MPS` / `MLX`):** **Cannot reach ≥2×.** Current `llama.cpp` (`~1.65 TFLOPS` / `118 tok/s` on 7B) is already at ~79% of the M1 GPU's ~2.09 TFLOPS practical GEMM ceiling (2.617 TFLOPS theoretical). Metal 4 (`MTLTensor`, `mpp::tensor_ops`) does not add tensor-core silicon to `apple7`.
2. **CPU AMX-only (`Accelerate`):** **Cannot reach ≥2×.** Capped at ~1.6–2.0 TFLOPS FP32 practical.
3. **ANE (`~5.5 TFLOPS` FP16) + GPU (`~2.09 TFLOPS` practical) Heterogeneous Prefill:** **The only architecture with ≥2× headroom** (~4.5–6.0+ TFLOPS combined practical compute, **2.7×–3.6×** over GPU-only baselines) while remaining within M1's **68.25 GB/s** unified memory bandwidth for `S ≥ 512` prompts. Requires static/enumerated prompt chunking (`ct.EnumeratedShapes`), 4-bit/palettized weight compression to fit 16 GB RAM, and zero-copy `IOSurface` / `MTLBuffer` handoff between ANE and Metal.

---

## Sources

1. Apple Inc., *Apple unleashes M1* (Nov 2020): https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/
2. Apple Inc., *Metal Feature Set Tables*: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
3. Apple Inc., *Metal Overview & Metal 4*: https://developer.apple.com/metal/
4. Apple Inc., *MTLTensor*: https://developer.apple.com/documentation/metal/mtltensor
5. Apple Inc., *MTL4MachineLearningCommandEncoder*: https://developer.apple.com/documentation/metal/mtl4machinelearningcommandencoder
6. Apple Inc., *MTLDevice.makeLibrary(source:options:)*: https://developer.apple.com/documentation/metal/mtldevice/makelibrary(source:options:)
7. Apple Inc., *Accelerate BLAS*: https://developer.apple.com/documentation/accelerate/blas
8. Apple Machine Learning Research, *Deploying Transformers on the Apple Neural Engine*: https://machinelearning.apple.com/research/neural-engine-transformers
9. Apple Open Source, *ml-ane-transformers*: https://github.com/apple/ml-ane-transformers
10. Apple Open Source, *coremltools*: https://github.com/apple/coremltools
11. Apple Open Source, *MLX*: https://github.com/ml-explore/mlx
12. `ggml-org/llama.cpp` Discussion #4167 (*Performance of llama.cpp on Apple Silicon M-series*): https://github.com/ggml-org/llama.cpp/discussions/4167
13. Philip Turner, *metal-benchmarks*: https://github.com/philipturner/metal-benchmarks
14. `corsix/amx`, *Apple AMX Instruction Set Documentation*: https://github.com/corsix/amx
15. `maderix/ANE`, *Apple Neural Engine Reverse Engineering & Benchmarks*: https://github.com/maderix/ANE
