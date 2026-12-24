---
status: accepted
---

# Native offline ANE Prefill Bundle and zero-Python CoreML emission

Heterogeneous ANE prefill (#214) measured `4.4–5.3 TFLOP/s` on Apple M1's Neural
Engine against `1.3–1.4 TFLOP/s` on Metal GPU, projecting `2.1–3.3×` faster
**Cold Prefill** on dense layers behind the **Prefill Runner** seam. Generating
statically shaped, 4-bit quantized CoreML layer graphs normally relies on
Python's `coremltools`, which already breaks under Homebrew Python 3.15 on this
host and conflicts with ADR-0005's single-binary, zero-Python workflow.
Furthermore, compiling 32 layers on the fly via `[MLModel compileModelAtURL:]`
spawns Apple's out-of-process `ANECompilerService` daemon—allocating temporary
memory outside the **Memory Ledger** and risking swap growth or 15–30s stalls
during live serving or **Model-Swap Turns**.

We will keep the entire production workflow (`m1infer pack`, `serve`, `bench`)
100% native C++/Objective-C++ with zero Python and zero new vendored libraries
(preserving ADR-0005's 4-library ceiling). Production **ANE Prefill Bundles**
will be built strictly offline by `m1infer pack --ane <model>` using a minimal,
in-house C++ protobuf wire-format encoder (~300–500 LOC emitting only the small
fixed MIL subset needed for 4-bit blockwise/LUT layer graphs plus `weight.bin`
and `Manifest.json`), compiled layer-by-layer via native `CoreML.framework`
into `~/Library/Caches/m1infer/ane/<model-fingerprint>/` (deleting each
intermediate `.mlpackage` immediately after compilation). `m1infer serve` and
`bench` will only *load* pre-compiled bundles and fall back cleanly to Metal
GPU when no bundle is present. A disposable Python `coremltools` script under
`scripts/` is permitted **only** for Stage 1's 1-layer parity, device-placement,
and handoff feasibility proof (and serves as the golden `.mlpackage` reference
for the Stage 2 C++ wire-emitter).

## Considered Options

- **Permanent Python `coremltools` converter under `scripts/`**: Fastest to
  build, but splits model preparation across two worlds (`m1infer pack` in C++
  vs a pinned Python 3.12 `uv` venv for ANE) and leaves the workflow fragile
  across macOS and Homebrew Python upgrades.
- **Vendor `libprotobuf` / `nanopb` + Apple `.proto` files**: Eliminates manual
  wire encoding, but violates ADR-0005's 4-library cap and pulls heavy build
  dependencies (`abseil`/`protoc`) for roughly ten fixed protobuf message types.
- **Lazy on-demand ANE compilation inside `m1infer serve`**: Avoids an explicit
  `pack --ane` step, but invokes `ANECompilerService` outside the **Memory
  Ledger** during live requests or **Model-Swap Turns**, risking swap spikes
  and multi-second cold stalls.

## Consequences

- ADR-0005's zero-Python build/runtime contract and 4-library ceiling remain
  intact for all production commands.
- `m1infer serve` stays fast-swap and strictly zero-swap: ANE compilation never
  runs during live serving, and missing bundles fall back transparently to
  Metal GPU.
- Stage 1 de-risks 4-bit ANE parity, `MLNeuralEngineComputeDevice` placement,
  and zero-copy `IOSurface` handoff latency before any C++ protobuf wire-writer
  effort is spent in Stage 2.
