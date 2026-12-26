# inference-engine (`m1infer`)

Single-user local text LLM inference engine for Apple M1 (16 GB unified memory).
Direct Metal execution with custom quantized kernels — no `ggml` graph runtime —
a 13.5 GiB `MemoryLedger` (14.0 GiB max), zero-copy weight buffers, and a
checkpointed paged Prefix State that survives branched turns and in-process
model swaps without swapping.

## Supported models

| GGUF architecture | Models | Residency |
|---|---|---|
| `qwen35`, `qwen35moe` | Qwen3.5-4B, Qwen3.6-35B-A3B | RAM-Resident / Expert-Streamed |
| `qwen3next` | Qwen3-Next-80B-A3B | Expert-Streamed |
| `qwen4exp` | Qwen4-35B-A3B (hybrid SSM + full attn, HC, PLE, sparse indexer) | Expert-Streamed |
| `gemma4`, `gemma4-assistant` | Gemma-4-12b (+ MTP draft), Gemma-4-26B-A4B | RAM-Resident / Expert-Streamed |
| `qwen2` | External Qwen2 draft backend | RAM-Resident |

- **Weights:** split GGUF v3 or lossless `.m1pack` v2 (`"M1PK"`, 16 KiB-aligned,
  `xxHash64`); `F32`, `F16`, `Q5_0`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`,
  `IQ4_NL`, `IQ3_S`, plus `BF16` for `qwen4exp`. No on-load repacking.
- **KV / state:** 256-token `Q8_0` KV Pages (`F16` opt-in) + FP32 SSM/conv
  Prefix Checkpoints; F16 inter-layer activations, FP32 accumulators.

## Build & run

Requires macOS on Apple Silicon, CMake >= 3.24, AppleClang (C++20 / Obj-C++).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Optional: lossless 16 KiB-aligned weight pack (faster expert streaming)
build/src/cli/m1infer pack model.gguf -o model.m1pack --verify

# Single-model benchmark
build/src/cli/m1infer bench --model model.gguf --prompt-tokens 1024 --max-tokens 64

# OpenAI-compatible server
build/src/cli/m1infer serve --config models.json --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"<id>","messages":[{"role":"user","content":"Hello"}]}'
```

Global flags (`--max-memory-gib`, `--prefix-store-dir`, `--prefix-store-gib`,
`--shader-dir`, `--no-shader-cache`) go before the subcommand; see
`m1infer serve --help`, `m1infer pack --help`, `m1infer bench --help`.

## Architecture at a glance

- **Metal substrate:** custom kernels in `shaders/` embedded via
  `cmake/ShaderEmbed.cmake` and `src/metal/shader_runtime.mm` (`MTLBinaryArchive`)
  — vectorized decode GEMV, tiled prefill MMA GEMM, fused MoE gather-GEMM,
  inline `Q8_0` paged FlashAttention, chunkwise GatedDeltaNet scan, Hyper-Connections,
  PLE, and sparse indexer.
- **Memory & I/O:** `ZeroCopyBuffer` (`vm_allocate` + `newBufferWithBytesNoCopy:`),
  `MemoryLedger`, 4 `F_NOCACHE` `pread()` workers in `ExpertStreamer`, and
  SLRU/TinyLFU `ExpertCache` with Mode-A prefill prefetch / Mode-B decode waves
  (`docs/ARCHITECTURE.md` §6).
- **Prefix State:** `PrefixCache` radix tree, `PrefixPool`, and 16 KiB-aligned NVMe
  `PrefixStore` with `PrefixCheckpoint` capture/spill (`docs/adr/0002`,
  `docs/ARCHITECTURE.md` §7).
- **Serve:** one generation loop in `src/server/real_engine.cpp` over family
  strategies, `ModelCoordinator` pressure/swap handling, streaming reasoning and
  tool-call parsers (`docs/adr/0006`, `0007`).
- **Terminology, decisions, spec:** `GLOSSARY.md`, `docs/adr/0001`–`0011`,
  `docs/ARCHITECTURE.md`.

## Status

Benchmarks on M1 16 GB are in `docs/benchmarks/` (baseline, cross-engine matrix,
stage diagnostics, bucket closeouts in `docs/research/`). Best measured MoE decode
is ~8.6 tok/s on Qwen3.6-35B-A3B and ~6.1–8.1 tok/s on Qwen4-35B-A3B — still
below the `bmoe`/`llama-server` reference floors; expert-cache hit rates (~0.91–0.97)
meet or beat the reference, so compute/kernel dispatch is the main gap.
Served speculative decoding covers Gemma-4 MTP and Qwen3-Next external draft;
Qwen4's `nextn` MTP head is bench-only (`bench --spec-nextn`). The offline ANE
prefill spike (`docs/adr/0010`) is opt-in and off by default.

## Verification

```sh
ctest --test-dir build --output-on-failure
cmake --build build --target bench   # Tier-2 gate suite (scripts/bench_suite.py)
M1INFER_STAGE_PROFILE=1 build/src/cli/m1infer bench --model model.gguf --max-tokens 8
```

Benchmark comparability requires a *Quiet Run* (idle, AC-powered, no swap growth;
see `GLOSSARY.md`). Issues, specs, and triage labels are tracked in GitHub Issues
per `AGENTS.md`.
