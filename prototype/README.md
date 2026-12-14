# THROWAWAY PROTOTYPE — Ticket #9 (M1 16 GB Hot-Path Validation)

> **WARNING: THROWAWAY PROTOTYPE CODE**
> This directory is a throwaway prototype built solely to validate [Prototype prefill and KV-cache hot path on M1 16 GB](https://github.com/jdestef90/inference-engine/issues/9) before assembling the final build-ready architecture spec. It lives on the throwaway `prototype/prefill-kv-hotpath` branch and is **not** production engine code.

## One-Command Run

```bash
./prototype/run_prototype.sh
```

Pass `--keep` to retain `prototype/.scratch_PROTOTYPE/` after the run, or `--skip-stress` to skip the 13.5–14.0 GiB live memory ceiling stress test.

## What It Exercises

1. **Suite 1 — Runtime Metal Compilation & `MTLBinaryArchive` Cache**: Cold `.metal` compile via `MTLDevice` (no Xcode `MetalToolchain`) vs warm `MTLBinaryArchive` reload.
2. **Suite 2 — Core Kernel Parity & Throughput**: `Q8_0`, `Q4_K`, `IQ4_XS` tiled `simdgroup_multiply_accumulate` GEMM (`M=512` vs `2048`) & decode GEMV (`M=1`), inline `Q8_0` vs `F16` 256-token paged-KV FlashAttention, fused MoE top-k gather-GEMM, and chunkwise `GatedDeltaNet` hybrid-SSM scan (`FP32` state + branched checkpoint parity).
3. **Suite 3 — Lossless Weight Pack vs Raw GGUF & Two-Mode Overlapped NVMe Streaming**: Packs 4 real `Qwen3.6-35B-A3B` MoE layers (1,024 experts = 1.60 GiB, 16 KiB-aligned), compares `F_NOCACHE` 4-thread `pread()` vs raw GGUF, tests `Prefill Staging Ring` (`2 × 408 MiB`) + `MTLSharedEvent` overlap, and benchmarks cached-first decode wave splitting.
4. **Suite 4 — Paged Prefix Radix Tree, NVMe Prefix Store, & Zero-Overlap `Model-Swap Turn`**: Real NVMe cold loads, hybrid-SSM branched `Warm Prefix Turn` (`~5.95K + 45` tokens), and zero-overlap `Model-Swap Turns` (`flush → release to 0 MiB → load → restore → suffix`) against #2's baseline.
5. **Suite 5 — Live 16 GB `Memory Ledger` Zero-Swap Ceiling Stress Test**: Steps `11.5 → 13.0 → 13.5 → 14.0 GiB` with 16 KiB-aligned `newBufferWithBytesNoCopy:`, page-faulted and touched by Metal, monitoring `vm.swapusage` with an automatic `>16 MiB` swap safety guard.
