---
status: accepted
---

# Direct Metal GPU-first substrate in C++20 / Objective-C++

We will build the v1 inference engine as a single native C++20 binary (with a thin Objective-C++ bridge for Metal and Apple frameworks) executing directly on Metal with vendored/adapted quantized GEMM `.metal` shaders, targeted custom Metal kernels, and native overlapped NVMe expert streaming—rather than linking `libggml` or `libmlx`, or implementing ANE+GPU hybrid execution in v1.

Measured M1 hardware ceilings show that GPU-only execution cannot beat `llama.cpp`'s cold dense prefill (~1.65 TFLOPS vs. 2.62 TFLOPS peak) by ≥2×, whereas real-world TTFT has 3×–50× headroom from eliminating branched-prefix misses on hybrid-SSM MoEs, in-process model switching with persisted prefix state, larger prefill batches, and custom quantized-KV/MoE kernels. Owning the Metal command-buffer loop directly makes overlapped NVMe expert streaming for 18–31 GiB MoEs and deterministic zero-swap 16 GB residency first-class while leaving a clean prefill-stage seam for optional ANE cold-prefill acceleration in v2.

## Considered Options

- **ANE + Metal GPU hybrid in v1**: The only path to ≥2× truly cold dense prefill (~5.5 TFLOPS FP16 on ANE), but rejected for v1 because CoreML/ANE requires static shape buckets, weight repacking, and graph compilation while offering no benefit for dynamic out-of-RAM MoE routing or recurrent SSM updates.
- **Stripped-down runtime over a vendored `libggml` + `ggml-metal` fork**: Faster initial coverage of GGUF quant types and ops, but rejected because `ggml_cgraph` / `ggml_backend_sched` fights overlapped async NVMe expert streaming, branched SSM state snapshots, and barrier elimination.
- **C++ or Python runtime over `MLX` (`libmlx`)**: Strong Metal `steel` GEMM kernels and prefix-trie caching, but rejected because MLX assumes RAM-resident unified-memory arrays, uses MLX affine quants rather than GGUF K-quants, and its lazy graph/allocator conflicts with deterministic 16 GB NVMe expert streaming.
- **100% from-scratch Metal shaders (including quantized GEMMs)**: Rejected to avoid spending weeks re-deriving M1's ~2.09 TFLOPS quantized GEMM ceiling when proven `.metal` GEMM math can be adapted directly.

## Consequences

- **Cold dense prefill stays ~1.0×–1.25× in v1**; the ≥2× TTFT bar is met on real-world workloads (12×–20× branched hybrid-SSM MoE turns, 10×–30× cross-model swap warm turns, 3×–6× large MoE cold loads, and ~1.2×–1.5× cold MoE/quantized-KV prefill) with ≥1.0× decode tok/s and 0 MiB swap growth.
- **Model-architecture surface stays intentionally narrow** (1–2 locked families in v1) so implementing and parity-testing the forward-pass ops directly on Metal remains lightweight.
- **Zero external toolchain or runtime bloat**: builds with the installed `clang++` + `cmake` and compiles `.metal` shaders at runtime via `MTLDevice.makeLibrary` without requiring Xcode's `MetalToolchain` or a Python runtime.
