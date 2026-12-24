# M1 Local Inference Engine (`m1infer`) — v1 Architecture Spec

A single-user, stripped-down Apple M1 (16 GiB unified memory) text LLM inference engine built in native C++20 / Objective-C++ directly on Metal, optimizing prompt processing / prefill / TTFT across **Cold Prefills**, branched **Warm Prefix Turns**, and **Model-Swap Turns** with `0.00 MiB` macOS memory paging.

> **Canonical vocabulary:** All domain terms in this spec follow [`GLOSSARY.md`](../GLOSSARY.md). Architectural rationale and considered alternatives live in [`docs/adr/0001`–`0007`](adr/).

---

## 1. Problem Statement & Target Hardware

Current local serving on the target M1 (`llama-server` + `bmoe-server-0.55.1` + `llama-swap`) suffers from three structural TTFT bottlenecks documented in [`docs/benchmarks/m1-16gb-baseline.md`](benchmarks/m1-16gb-baseline.md):

1. **Process-respawn swaps wipe 100% of KV state**: `llama-swap` kills and respawns child servers on every model switch, causing `34.0–152.9s` return TTFT (`cache_n = 0`) and `34.4–40.2s` MoE cold loads.
2. **Branched-prefix misses on hybrid-SSM MoEs**: `bmoe` misses branched prefixes on `Qwen3.6-35B-A3B` (`37.12s` vs `0.52s` on `Qwen3.5-4B`) because it lacks **Prefix Checkpoints** for non-trimmable recurrent state.
3. **Runtime overhead & barrier-heavy prefill**: `llama.cpp` / `bmoe` lose real-world TTFT to `512`-token prefill chunks, separate `Q8_0`-to-`F16` KV materialization passes, 3-kernel `MUL_MAT_ID` MoE barriers, and unaligned random `pread()`s across raw GGUF expert tensors.

### Target Hardware & Host Floor

| Component | Specification |
|---|---|
| **Host** | Base Apple M1 Mac Mini, 16 GiB unified memory (`~68.25 GB/s` bandwidth), 8-core CPU (4P/4E), 8-core GPU (Metal 4), 16-core ANE |
| **OS & Toolchain** | macOS 26.6.2 (Build `25G83`), `iogpu.wired_limit_mb = 14336`, `clang++`, `cmake` (no Xcode `MetalToolchain` or Python runtime required to build/run) |
| **Post-Cleanup Idle Floor** | `~1.40–1.44 GiB` headless idle (`1.817 GiB` observed `Wired+Anon+Comp`), leaving `13.5–14.0 GiB` **Memory Ledger** headroom (validated in [host cleanup](https://github.com/jdestef90/inference-engine/issues/14)) |

**Primary goal:** `≥ 2×` real-world TTFT improvement over the baseline, `≥ 1×` decode tok/s parity, `0.00 MiB` macOS swap growth inside 16 GiB, and native on-demand model switching with clean coexistence alongside an external multimodal engine.

---

## 2. User Stories & Core Operational Scenarios

1. As a local coding-agent user (e.g., OpenCode over LAN), I want **Warm Prefix Turns**—both linear continuations and branched sub-agent forks—to reuse **Prefix State** (attention **KV Pages** plus hybrid **Prefix Checkpoints**) so TTFT drops from `37–51s` to sub-second on hybrid-SSM MoEs.
2. As a single user switching between dense and MoE models, I want **Model-Swap Turns** to flush outgoing **Prefix State** to the NVMe **Prefix Store**, release 100% of outgoing GPU/RAM buffers before loading the incoming model, and restore persisted prefixes in `< 200 ms`.
3. As a user configuring model personas, I want same-weight aliases in `models.json` (e.g., `Gemma-4-26B-A4B` / `Gemma-4-26B-A4B-Code`) to switch in `0 ms` without unloading weights or **Prefix State**.
4. As an operator running an external multimodal engine on the same 16 GiB host, I want `m1infer serve` to start unloaded (`~50 MiB`), auto-evict idle models after `600s` (configurable), and expose synchronous `POST /unload` (with optional `force=true`) that returns `200` only after resident model memory reaches `0`.
5. As a user with large MoE GGUF models, I want `m1infer pack` to losslessly convert an **Expert-Streamed** MoE into a self-contained 16 KiB-aligned **Weight Pack** (`.m1pack`) for single-`pread()` expert misses, while still allowing raw `.gguf` execution as an automatic fallback.
6. As an agent client using reasoning and tool-calling models (`qwen35`/`qwen35moe`, `qwen4exp`, `gemma4`), I want `minja` chat-template rendering, native streaming `delta.reasoning_content` / `delta.tool_calls` parsing, `reasoning_budget` enforcement, and SSE `: keep-alive` heartbeats during swaps and long prefills.
7. As a user cancelling a long **Cold Prefill** mid-flight, I want `m1infer` to abort cleanly at the next `2,048`-token chunk boundary while committing completed **KV Pages** and an abort-boundary **Prefix Checkpoint** so retrying with a minor edit is nearly instant.
8. As a host operator, I want the **Memory Ledger** to enforce a `13.5 GiB` default ceiling (up to `14.0 GiB` via `--max-memory-gib`), react to live macOS memory pressure by shedding caches and stepping down chunks rather than paging to swap, and fail fast with `400 context_length_exceeded` rather than silently truncating prompts.
9. As a developer verifying engine correctness and speed, I want fast offline C++ `ctest` unit/kernel tests plus an on-demand Python parity and benchmark suite (`--dump-logits`, `F16` KV toggle) gated against [`docs/benchmarks/m1-16gb-baseline.json`](benchmarks/m1-16gb-baseline.json).

---

## 3. Decision Index

| Artifact | Scope & Role |
|---|---|
| [`ADR-0001`](adr/0001-direct-metal-gpu-first-substrate.md) | Single-binary C++20/Obj-C++ Direct Metal GPU-first substrate; adapted GEMM math + 3 custom kernels + v2 ANE seam |
| [`ADR-0002`](adr/0002-checkpointed-paged-prefix-cache.md) | 256-token `Q8_0` **KV Page** radix tree, hybrid **Prefix Checkpoints**, multi-branch active-tip retention & active-context-first spill, uncompressed 16 KiB NVMe **Prefix Store** |
| [`ADR-0003`](adr/0003-v1-model-surface-and-weight-pack.md) | Model surface: `qwen35`/`qwen35moe` + `gemma4` (4 models + `gemma4-assistant`) plus `qwen4exp` on `feat/qwen4exp`, 7 quant formats (+`BF16` indexer), lossless `.m1pack` **Weight Pack**, scan-resistant **Expert Cache** + **Prefill Staging Ring** |
| [`ADR-0004`](adr/0004-direct-metal-pipeline-and-streaming.md) | `2,048`-token prefill chunks, 3 zero-copy Metal regions, 3 custom kernels, two-mode `F_NOCACHE` NVMe streaming via `MTLSharedEvent`, **Prefill Runner** seam, GPU top-k/CPU sampling, GPU-chained MTP |
| [`ADR-0005`](adr/0005-cmake-build-shader-packaging-and-vendored-deps.md) | `m1infer` CLI (`serve`/`pack`/`bench`), static libs (`core`/`weights`/`metal`/`server`), embedded `.metal` + `MTLBinaryArchive`, 4 vendored deps, two-tier verification |
| [`ADR-0006`](adr/0006-memory-ledger-and-model-coordinator.md) | `13.5 GiB` **Memory Ledger** (`14.0 GiB` max), fixed load-time **Residency Mode** partitions, zero-overlap **Model-Swap Turns**, `600s` idle-evict, `POST /unload`, pressure backpressure |
| [`ADR-0007`](adr/0007-http-api-streaming-and-abort-contract.md) | Minimal OpenAI HTTP/SSE API, `models.json` + `0 ms` aliases, `minja` + family streaming parsers, bounded prefix-affinity queue (`8`, FIFO + aging), `2,048`-chunk abort preservation |
| [`ADR-0008`](adr/0008-prefill-runner-seam-and-moe-adapters.md) | Keep the **Prefill Runner** seam for dense layer stages (v2 ANE hook); delete the MoE pass-through adapters and their duplicate `LayerWeightsView` arrays |
| [`ADR-0009`](adr/0009-memory-pressure-port-and-platform-adapter.md) | Memory-pressure listener is a **core port** with a **platform** (Darwin) adapter and one bitmask-to-level mapping; amends ADR-0005 to allow platform `.mm` bridges, leaves ADR-0006 untouched |
| [`ADR-0010`](adr/0010-native-offline-ane-prefill-bundle.md) | Native offline **ANE Prefill Bundle** via zero-dep C++ MIL wire-writer in `m1infer pack --ane` (throwaway Python only for Stage 1 proof); preserves ADR-0005 and keeps `serve` strictly zero-compile/zero-swap |
| [`ADR-0011`](adr/0011-adaptive-expert-streamed-prefill-chunks.md) | Amends ADR-0004 & ADR-0007 to default **Expert-Streamed** prefill chunks to `4,096` tokens (`4096→2048→1024→512` under pressure) while keeping `2,048` on **RAM-Resident** models |
| [Baseline Report](benchmarks/m1-16gb-baseline.md) | Empirical M1 16 GB baseline (`llama-server`, `bmoe`, `llama-swap`) & raw JSON ([`m1-16gb-baseline.json`](benchmarks/m1-16gb-baseline.json)) |
| [Hot-Path Prototype](https://github.com/jdestef90/inference-engine/issues/9) | Validated `MTLBinaryArchive` (`0.30 ms`), bit-exact `GatedDeltaNet` SSM checkpoints (`151×`), `0.93–1.22s` **Model-Swap Turns** (`28×–126×`), `~91%` NVMe overlap, `0.00 MiB` swap up to `14.0 GiB`; surfaced `vm_allocate` & GEMV invariants |

---

## 4. Build Architecture & Module Boundaries

### Binary & Internal Static Libraries

Single native C++20 CLI binary **`m1infer`** with three subcommands (`serve`, `pack`, `bench`) backed by four internal CMake static libraries and separate CTest executables:

```
m1infer (CLI: serve | pack | bench)
 ├── server  (cpp-httplib HTTP/1.1 + SSE, FIFO queue, models.json, minja + streaming parsers)
 ├── core    (Memory Ledger, Model Coordinator, Paged Radix Tree, Prefix Store, tokenizers, sampler, Prefill Runner)
 ├── weights (GGUF parser, .m1pack reader/writer, model metadata & tensor descriptors)
 └── metal   (Isolated .mm/-fobjc-arc Obj-C++ bridge, MTLBinaryArchive cache, command buffers, F_NOCACHE I/O + MTLSharedEvent)
```

- **Compiler flags**: Release `-std=c++20 -O3 -mcpu=apple-m1`; Debug/Sanitizer option `-O1 -g -fsanitize=address,undefined`; `-Wall -Wextra -Wpedantic` on first-party targets only (`third_party/` included as `SYSTEM`).
- **Objective-C++ isolation**: `.mm` and `-fobjc-arc` apply strictly to `metal`.
- **Apple frameworks**: `Metal` and `Foundation` linked to `metal`; `Accelerate` linked to `core` for CPU-side reference math and small vector ops. The ANE prefill spike (#214, default-off) additionally links `CoreML`, `CoreVideo` and `IOSurface` to `metal` for the zero-copy `MTLBuffer`/`MLMultiArray` shared surface; it is behind `M1INFER_ANE_PREFILL` and not part of the production path.
- **Vendored `third_party/` (exactly 4 zero-dependency libs)**:
  1. `cpp-httplib` (HTTP/1.1 + SSE)
  2. `nlohmann/json` (wrapped behind thin `.cpp` translation units so header parsing never slows core rebuilds)
  3. `minja` (Jinja2 chat-template subset for GGUF `tokenizer.chat_template`)
  4. `doctest` (test-only; never linked into `m1infer`)
- **Embedded `.metal` shaders & cache**: Pure-CMake build-time script embeds all `.metal` sources as C++ byte arrays with a build-time SHA-256 hash (zero Python or Xcode `MetalToolchain` build dependency). Supports `--shader-dir <path>` developer override and `--no-shader-cache`. Compiled GPU pipelines cache atomically in `~/Library/Caches/m1infer/shaders/` via `MTLBinaryArchive`, keyed by shader SHA-256 + macOS/GPU version, and auto-rebuild on mismatch.

---

## 5. Model Surface & Binary Weight Formats

### Target Models & Residency Modes

| Model ID | GGUF Arch | File Size | Structure | Residency Mode |
|---|---|---:|---|---|
| **`Qwen3.5-4B`** | `qwen35` | `2.71 GiB` | 32L: 24 `GatedDeltaNet` SSM + 8 full attn (`16Q/4KV`, `d=256`), SwiGLU dense | **RAM-Resident** (direct `.gguf`) |
| **`Gemma-4-12b`** | `gemma4` | `8.01 GiB` (+ `444 MiB` `mtp-gemma-4-12b-it.gguf`) | 48L: 5:1 SWA-1024 (`8KV`, `d=256`) + global (`1KV`, `d=512`), GeGLU dense + 4L `Q8_0` MTP | **RAM-Resident** (direct `.gguf`) |
| **`Gemma-4-26B-A4B`** | `gemma4` | `12.68 GiB` (`2.40 GiB` dense + `10.26 GiB` experts) | 30L: 5:1 SWA-1024 + global (`2KV`), 128/8 MoE | **Expert-Streamed** (`.m1pack` / `.gguf` fallback) |
| **`Qwen3.6-35B-A3B`** | `qwen35moe` | `18.35 GiB` (`~1.60 GiB` dense + `15.94 GiB` `IQ4_XS` experts) | 40 activeL (30 SSM + 10 full attn), 256/8 MoE + shared expert *(skip `blk.40`)* | **Expert-Streamed** (`.m1pack` / `.gguf` fallback) |
| **`Qwen3-Next-80B-A3B`** | `qwen3next` | `39.9 GiB` (`42.8 GB`) | 48L: 36 `GatedDeltaNet` SSM + 12 full attn (`16Q/2KV`, `d=256`), 512/10 MoE + shared expert | **Expert-Streamed** (`.m1pack` / `.gguf` fallback) |
| **`Qwen4-35B-A3B`** *(post-v1, `feat/qwen4exp`)* | `qwen4exp` | `30.83 GiB` (2 shards; `~11.0 GiB` PLE table) | 41L (30 SSM + 11 full attn), 256/8 MoE + shared expert, 4-stream Hyper-Connections, `BF16` Sparse Attention Indexer, MTP `nextn` head | **Expert-Streamed** (split `.gguf` / `.m1pack`) |

- **Quantization matrix (7 formats + `F32`/`F16`, plus `BF16` for `qwen4exp`'s Sparse Attention Indexer)**: `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`.
- **Tokenizers**: Native C++ `qwen35` byte-BPE and `gemma4` tokenizers driven directly from GGUF / `.m1pack` metadata (`qwen4exp` uses the GGUF `gpt2`/`qwen4` byte-BPE metadata through the same path).

### `.m1pack` v2 Binary Weight Pack Contract (`m1infer pack`)

> **Breaking change (v1 → v2):** the header now carries the PLE extent table and PLE streamed region. A pack written with `format_version = 1` is rejected at open time with an error that names the pack's version and tells the user to repack with `m1infer pack`; no v1 header is parsed for v2 fields.

1. **Header (16 KiB-aligned)**: Magic `"M1PK"`, `format_version = 2`, `xxHash64` checksum covering header and index tables, model architecture metadata offsets, and the dense/expert/PLE table and region offsets.
2. **Verbatim GGUF KV metadata blob**: Preserves all GGUF metadata keys verbatim so tokenizers and `minja` chat templates behave identically without an external sidecar.
3. **Contiguous pinned dense region (16 KiB-aligned)**: All embeddings, norms, attention, SSM, router, and shared-expert tensors packed sequentially for single-shot `F_NOCACHE` cold loading.
4. **Expert extent table & 16 KiB-aligned payload**: Indexed by `(layer, expert_id)`, packing `gate`, `up`, and `down` projection blocks side by side on 16 KiB boundaries with zero re-quantization (exact bit-for-bit parity with raw GGUF), collapsing 2–3 random unaligned `pread()`s per expert miss into **1 aligned `pread()`**.
5. **PLE extent table & 16 KiB-aligned streamed region**: The `qwen4exp` per-layer n-gram embedding table is kept out of the pinned dense region and packed as its own 16 KiB-aligned extent (lossless, zero re-quantization), so a PLE cache miss is also **1 aligned `pread()`**. The header exposes the region offset/size and each extent's tensor shape, type, aligned size and payload size; raw split-GGUF execution remains the automatic fallback. `m1infer pack --verify` checks that every PLE extent's payload and zero alignment padding match the source GGUF bit-for-bit and that the extents tile the region exactly.

---

## 6. Direct Metal Execution Pipeline, Custom Kernels & NVMe Streaming

### Command-Buffer Cadence & Zero-Copy Memory Regions

- **Prefill**: Adaptive `2,048`-token chunks (stepping `2,048 → 1,024 → 512` under macOS memory pressure).
- **Decode**: 1 double-buffered `MTLCommandBuffer` per decode token for the RAM-resident families. The `qwen4exp` Expert-Streamed runner batches each layer into one or two command buffers (the CPU router top-k boundary remains per layer), about `82` waits per token instead of `~500`; see [`qwen4exp-decode-profile.md`](benchmarks/qwen4exp-decode-profile.md).
- **Three `MTLResourceStorageModeShared` regions** (all tracked by **Memory Ledger**):
  1. **Pinned & Expert Pool**: 16 KiB page-aligned `newBufferWithBytesNoCopy:` regions for direct NVMe-to-GPU `pread()`.
  2. **Paged KV Pool**: 256-token `Q8_0` **KV Pages** (`K=Q8_0, V=Q8_0`; opt-in `F16` diagnostic toggle).
  3. **Activation Scratch**: Single layer-aliased `MTLHeap`.
- **Prototype #9 Reclamation Invariant**: All large `newBufferWithBytesNoCopy:` host allocations MUST be backed by `vm_allocate`/`vm_deallocate` (or `mmap(MAP_ANON)`/`munmap`) rather than `posix_memalign`/`free` so synchronous clean-unload and **Model-Swap Turns** drop `phys_footprint` immediately instead of deferring OS reclamation. Exception (documented in #214): the ANE spike's shared surface wraps an `IOSurfaceGetBaseAddress` with `deallocator:nil`, so the IOSurface owns the memory; it is default-off and outside the Model-Swap path, and the IOSurface release drops the footprint when the surface is destroyed.

### Kernel Boundary & Precision Contract

- **Adapted `ggml-metal` Quantized Math**: Vectorized GEMM/GEMV shaders for the 7 locked quant formats (no `ggml` graph runtime). **Prototype #9 Bandwidth Invariant**: Decode GEMV kernels MUST retain `ggml-metal`'s vectorized inner loops to match baseline memory-bandwidth utilization on M1 (`~68.25 GB/s`).
- **Three Custom Metal Kernels**:
  1. **Inline `Q8_0` 256-token Paged-KV FlashAttention** (global & SWA-1024; zero `F16` materialization barrier; opt-in `F16` parity path).
  2. **Fused MoE Top-k Gather-GEMM** (reads directly from **Expert Cache** and **Prefill Staging Ring**, replacing `MUL_MAT_ID`'s 3-kernel + full-barrier sequence).
  3. **Fused Chunkwise `GatedDeltaNet` Hybrid-SSM Scan** (processes prefill chunks on GPU and emits exact `FP32` snapshots at **Prefix Checkpoint** boundaries).
- **Sparse Attention Indexer (`qwen4exp`)**: block scoring and exact top-k selection over one shared `F16` K head, then `si_gather_attention` over the selected KV blocks. The gather kernel reads the main KV Pages as `F16`, so the indexer only runs with `F16` KV Pages. The served path uses `Q8_0` KV Pages, so it runs dense attention there; `GET /status` reports `sparse_indexer.enabled = false` with the reason, and a `Q8_0` gather kernel is the prerequisite for enabling it.
- **Math precision**: `F16` inter-layer activations; `FP32` RMSNorm, RoPE, softmax, GEMM accumulators, and strict `FP32` `GatedDeltaNet` SSM state.

### Two-Mode NVMe Expert Streaming & `Expert Cache`

- **Transport**: 4 async I/O worker threads issuing `pread()` + `F_NOCACHE` directly into `MTLResourceStorageModeShared` buffers, synchronized with Metal via `MTLSharedEvent`.
- **Mode A — Prefill (`≥ 256` tokens)**: Proactive next-layer prefetch into the double-buffered **Prefill Staging Ring** (`~700–1280 MiB`), hiding ~90%+ of NVMe latency without polluting hot decode experts.
- **Mode B — Decode & Small Turns (`< 256` tokens)**: **Cached-first wave splitting**—dispatch shared expert + **Expert Cache** hits immediately while streaming missing experts in parallel via `MTLSharedEvent`.
- **Eviction**: Frequency-biased **SLRU / TinyLFU** **Expert Cache** targeting `≥ 90%` warm hit rate on `Qwen3.6-35B-A3B`.

### `Prefill Runner`, Sampling, & External MTP

- **`Prefill Runner` seam (v2 ANE hook)**: Layer-stage execution interface accepting `(activation_chunk, layer_weights_view, active_prefix_state)` and producing `(updated_activations, written_kv_pages, prefix_checkpoints)`, keeping the prefix tree, **Prefix Store**, decode loop, and HTTP server decoupled from the compute backend. The dense `qwen35`/`gemma4` runners implement it; the MoE runners call their own layer stage directly and would implement the interface on the runner itself if an ANE MoE backend ever needs one (ADR-0008).
- **Split sampling**: GPU top-k pre-filter (`≤ 256` candidates, `< 2 KiB` transfer) + CPU final sampling (temperature, top-p, top-k, min-p, penalties, stop tokens), guaranteeing deterministic greedy argmax at `temperature: 0`.
- **External MTP (`Gemma-4-12b` + `gemma4-assistant`)**: Chain up to `K = 4` (adaptive) draft steps 100% on GPU with zero CPU round-trips, verify `K+1` tokens in one batched `Gemma-4-12b` Metal pass, and roll back rejected tail tokens in place inside the active **KV Page**.
- **Embedded MTP (`Qwen4-35B-A3B` `nextn` head)**: The `nextn` block is classified at bind time (`Qwen4ExpTensorRole::Nextn`) and its head tensors are loaded deliberately, but it is never executed: the trunk runs `block_count - nextn_predict_layers` layers with no KV or recurrent state for the MTP block. Speculative decoding through this head is deferred to a later milestone.

---

## 7. Checkpointed Paged Prefix Cache & NVMe Prefix Store

- **Structure**: **Paged Block Radix Tree** using **256-token `Q8_0` KV Pages** (copy-on-write across branches, exact token-level trimming on the active tail page, strict longest-common-prefix matching only—no RoPE shifting).
- **Polymorphic layer-state seam**: Every layer exposes `PagedGlobalKV`, `SlidingWindowKV` (CoW 256-token pages), or `OpaqueCheckpointState` (`FP32` SSM/conv + auxiliary state).
- **Automatic Prefix Checkpoints**: Captured at (1) end of `system` + tool definitions, (2) end of each completed turn, (3) every `4,096` tokens in long prefills, and (4) fast `< 1 ms` abort-boundary capture if `≥ 1,024` new tokens ran since the last checkpoint.
- **Two-tier checkpoint retention & active-context-first spill invariant**:
  - **In-branch historical checkpoints** (intermediate `4,096`-token and earlier-turn snapshots inside a single branch) obey a `≤ 40%` soft cap of **Prefix State** RAM and spill to the **Prefix Store** first (down to `0` historical checkpoints in RAM) as active context grows.
  - **Active branch tip checkpoints** (the end-of-turn **Prefix Checkpoint** for each concurrent session or subagent branch) are never silently discarded on a branch switch. When concurrent active sessions exceed the **Prefix State** RAM cap (e.g., `78.9K` main + `34.0K` + `28.1K` subagents ≈ `1.71 GiB`), evicted branch **KV Pages** and their tip **Prefix Checkpoint** flush synchronously to the **Prefix Store** before RAM reclamation so returning to an evicted branch restores in `< 500 ms` instead of forcing a full cold re-prefill.
  - Cold RAM pages evict via reference-counted, branch-aware LRU (unshared leaves → older side branches → shared trunks).
- **NVMe Prefix Store**:
  - Default directory: `~/Library/Caches/m1infer/prefix-store/` (overridable via `--prefix-store-dir`; disk quota `--prefix-store-gib`, default `16`, LRU-evicted).
  - Format: Uncompressed, 16 KiB-aligned per-segment binary extents + atomic manifest with `xxHash64` checksums, keyed by `(model_file_fingerprint, cache_format_version, kv_quant, token_hash_chain)`. A cold restore validates the segment header and every slice's payload `xxHash64`; a warm restore that skips already-resident prefix pages does not re-read or re-hash those pages (the payload hash covers the whole slice), so it validates the header and slice descriptors but trusts the resident prefix and the tail it reads.
  - Write policy: Synchronous flush on swap, unload, graceful shutdown, and RAM eviction (including evicted active branch tips and their tip **Prefix Checkpoints**) for prefixes `≥ 512` tokens; throttled async write-behind for `≥ 2,048`-token prefills (automatically paused whenever NVMe expert streaming is active).

---

## 8. 16 GB Memory Ledger & Zero-Overlap Model Coordinator

### Budget Partition & Pressure Valve

- **Ceiling**: **`13.5 GiB` default hard ceiling** (overridable up to `14.0 GiB` via `--max-memory-gib`) + live `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` listener. *(Confirmed by live M1 telemetry: running `opencode` + `opencode serve` locally on the same host adds `~560 MiB` on top of the `~1.44 GiB` headless OS floor—`~2.0 GiB` total—leaving `13.5 GiB` as the safe default ceiling with `0.00 MiB` swap growth.)*
- **Fixed load-time Residency Mode partitions**:
  - **RAM-Resident** (`Qwen3.5-4B` `2.71 GiB`, `Gemma-4-12b` + MTP `8.45 GiB`): pinned weights + `~0.50–0.55 GiB` scratch, with `100%` of remaining budget (`~10.2 GiB` / `~4.5 GiB`) available as lazy **Prefix State**.
  - **Expert-Streamed** (`Qwen3.6-35B-A3B`, `Gemma-4-26B-A4B`): pinned non-experts (`1.60–2.40 GiB`) + permanently reserved **Prefill Staging Ring** (`~700–1280 MiB`) + activation scratch (`~0.35 GiB`) + fixed `1.75 GiB` lazy **Prefix State** cap (`~150K–220K` tokens; multi-session `~140K` working sets spill evicted branch tips cleanly to the NVMe **Prefix Store**) + `100%` of remaining budget (`~7.8–9.0 GiB`) for the **Expert Cache**.

### Zero-Overlap Coordinator & Coexistence Contract

1. **Idle startup**: `m1infer serve` boots unloaded (`~50 MiB` RSS, optional `--preload <model>`).
2. **Same-weight aliases**: Switch in `0 ms` without unloading.
3. **Cross-model Model-Swap Turn (5-step zero-overlap)**: drain/cancel active request → flush eligible **Prefix State** (`≥ 512` tokens) to **Prefix Store** → release `100%` of outgoing Metal/`vm_allocate` buffers and verify GPU idle + `0 MiB` model ledger → load incoming model/pools → restore matching prefix from **Prefix Store**.
4. **Multimodal coexistence**: Configurable `idle_evict_sec` (default `600`, `0` = disabled) + synchronous `POST /unload` (drains active turn, or aborts immediately with `force=true`, flushes **Prefix State**, releases 100% of model RAM, responds `200` only after resident model bytes reach `0`). To meet the `< 50 MiB` post-unload footprint contract, `m1infer serve` re-execs itself once at startup with `MallocLargeCache=0` (libmalloc reads that variable only at process start); setting `MallocLargeCache` in the launching environment or `M1INFER_NO_REEXEC` disables the re-exec. The unload gate therefore depends on the environment of the process that launched `m1infer`, not on a runtime toggle.
5. **Context & memory-pressure backpressure**: Effective max context is `min(model_arch_max, ledger_prefix_capacity)`. Oversized prompts fail fast with `400 context_length_exceeded` (reporting `prompt_tokens` and `max_context_tokens`); generation hitting the cap ends with `finish_reason: "length"`. Under macOS memory pressure: shed cold **Prefix State** → trim **Expert Cache** in `256 MiB` steps → step prefill chunks down (`2,048 → 1,024 → 512`) → return retryable `503 Service Unavailable`.

---

## 9. HTTP API, Registry, Streaming Parsers, Queue & Operational Defaults

- **Routes**: `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /v1/models/{id}`, `GET /health`, `GET /status` (active model, **Residency Mode**, **Memory Ledger** partition, **Prefix Store** stats, `qwen4exp` PLE cache stats, queue depth), `POST /unload` (`?force=true` or `{"force": true}`).
- **Bind & auth**: Defaults to `127.0.0.1:8080` (`--host`, `--port`), optional `--api-key` (ignores dummy `Bearer` headers when unset).
- **Registry (`--config models.json` + `--model <path>` shorthand)**: Maps model/alias IDs to `.m1pack`/`.gguf` path, optional draft model, sampling defaults (`temperature`, `top_p`, `top_k`, `min_p`, `reasoning_budget`), and `idle_evict_sec`. Precedence: request > `models.json` > engine default.
- **Templates & family streaming parsers**: `minja` renders GGUF chat templates (`tools`, multi-turn `tool_calls`/`tool`). Native C++ streaming parsers emit `delta.reasoning_content` and `delta.tool_calls` (`finish_reason: "tool_calls"`) for `qwen35`/`qwen35moe` (`<think>...</think>`, XML `<tool_call><function=...>`), `qwen3next` (` thinking...</think>`, JSON `<tool_call>{"name":...,"arguments":...}`), and `gemma4` (`<|channel>thought...<channel|>`, `<|tool_call>call:...<tool_call|>`), enforcing `reasoning_budget` (`>0` injects family closing tag cleanly at arbitrary mid-word, mid-UTF-8, or mid-code-fence/XML-fragment token boundaries—observed on ~21% of live coding-agent turns—then immediately transitions to `delta.content` or multi-tool `delta.tool_calls`; `0` disables; `-1` unlimited) and falling back to raw `delta.content` on malformed/truncated tool calls.
- **Errors & field handling**: OpenAI JSON error envelope (`{"error": {"message", "type", "code"}}`): `400` on `context_length_exceeded`, image/audio parts, `n > 1`, `logprobs: true`, `json_schema`, or forced tool grammars; `401` on key mismatch; `404` on unknown model; `503` + `Retry-After` on full queue, active unload, or memory pressure. Harmless SDK metadata (`store`, `user`, `metadata`, `parallel_tool_calls`, `n: 1`) is ignored.
- **SSE wire contract**: `text/event-stream` (`data: {...}\n\n`, ending with `data: [DONE]\n\n`) with `: keep-alive\n\n` heartbeats during **Model-Swap Turns** and between `2,048`-token prefill chunks. Emits `usage` (`prompt_tokens_details.cached_tokens`) and `timings` (`prompt_n`, `cache_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_second`, `swap_ms`, `prefix_restore_ms`).
- **Queue & abort contract**: Bounded prefix-affinity queue (max depth `8`, instant drop on disconnect): FIFO by default, preferring a queued request whose prompt extends the currently resident branch tip when multiple requests are waiting, subject to a strict starvation-aging bound (max `2` consecutive skips per queued waiter). Poll disconnect before every `2,048`-token prefill chunk and every decode token: drain active `MTLCommandBuffer`, commit completed `256`-token **KV Pages** + `< 1 ms` abort-boundary **Prefix Checkpoint** (if `≥ 1,024` new tokens ran), and discard partial chunk or incomplete assistant tail.
- **Logging & graceful shutdown**: Single-line `key=value` logs to `stderr` (`--log-level info|debug|warn|error`); `SIGINT`/`SIGTERM` drain/abort cleanly and flush eligible `≥ 512`-token **Prefix State** to **Prefix Store** before exiting.

---

## 10. Testing Strategy, Verification Seams & Quantitative Release Gates

### Two-Tier Verification Architecture

- **Tier 1 (`ctest`)**: Offline C++ unit and synthetic Metal kernel tests (`doctest`) covering GGUF/`.m1pack` parsing, `qwen35`/`qwen4exp`/`gemma4` tokenizers, `minja` + streaming parsers, Paged Radix Tree / **Prefix Store** extents, **Memory Ledger** accounting, and synthetic Metal kernel math—requiring zero large model weights.
- **Tier 2 (`scripts/`, stdlib Python 3)**: On-demand parity and M1 benchmark harness extending [`scripts/benchmark_baseline.py`](../scripts/benchmark_baseline.py) against [`docs/benchmarks/m1-16gb-baseline.json`](benchmarks/m1-16gb-baseline.json), using `m1infer bench --dump-logits`, the `F16` KV toggle, and `POST /unload` + `GET /status` (wired to CMake targets such as `bench`).

### Quantitative v1 Release Gates

| Gate | Hard Pass/Fail Threshold |
|---|---|
| **Numerical Parity** | Greedy `temp=0` top-1 exact match (1st token + 32-token continuation) and logit cosine `≥ 0.999` (`≥ 0.9999` with `F16` KV toggle) across all 4 models on **Cold Prefills** and branched **Warm Prefix Turns** |
| **TTFT & Cold Load** | `≥ 2×` real-world TTFT improvement on branched **Warm Prefix Turns** and **Model-Swap Turns** (target `≥ 10×` on hybrid-SSM branches & swaps); **Multi-Session Ping-Pong**: interleaving a `~64K` main session + `~16K` subagent + stray `~2K` prompt on hybrid-SSM models preserves `> 90%` prefix reuse (`cache_n`) via RAM radix tree or `< 500 ms` NVMe **Prefix Store** restore; `≥ 3×` MoE cold-load speedup (`< 5s` vs `34.4–40.2s`); `≥ 1.0×` dense **Cold Prefill** speed |
| **Decode Parity** | **RAM-Resident**: `≥ 1.0×` (`Qwen3.5-4B` `≥ 16.0 t/s`, `Gemma-4-12b` w/ MTP `≥ 9.6 t/s`); **Expert-Streamed**: `≥ 0.95×` floor / `≥ 1.0×` target (`Gemma-4-26B-A4B` `≥ 8.5 t/s` / target `8.9+`, `Qwen3.6-35B-A3B` `≥ 10.5 t/s` / target `11.0+`, `Qwen4-35B-A3B` `≥ 7.8 t/s` / target `8.2+` with `≥ 90%` warm **Expert Cache** hit rate) |
| **Zero Swap & Unload** | `0.00 MiB` macOS `vm.swapusage` delta across a full model rotation (Qwen4 included) at `13.5 GiB` default ceiling; `< 50 MiB` process `phys_footprint` within `2s` of synchronous `POST /unload`, with Qwen4 resident bytes (including the PLE cache's **Memory Ledger** share) at `0` before the response |

---

## 11. Vertical Milestone Progression (M1–M6)

1. **M1 — `RAM-Resident` `Qwen3.5-4B` Tracer Bullet**: CMake layout, embedded `.metal` + `MTLBinaryArchive`, **Memory Ledger** (`vm_allocate` zero-copy pools), GGUF loader, `qwen35` tokenizer, **Prefill Runner** + decode loop (`GatedDeltaNet` SSM + inline `Q8_0` paged FlashAttention), verified via `m1infer bench --dump-logits`.
2. **M2 — Paged Prefix Cache & NVMe `Prefix Store`**: 256-token `Q8_0` **KV Pages** radix tree, structural + `4,096`-token **Prefix Checkpoints** with active-context-first spill, and 16 KiB-aligned **Prefix Store** verified on branched **Warm Prefix Turns** and restarts.
3. **M3 — `m1infer serve` HTTP API & Zero-Overlap Model Coordinator**: OpenAI endpoints, `models.json` registry + `0 ms` aliases, `minja` + `qwen35` streaming reasoning/tool-call parser, SSE heartbeats/`timings`, bounded prefix-affinity queue (`8`, FIFO + aging), `2,048`-chunk abort preservation, `POST /unload`, `600s` idle-evict, and zero-overlap **Model-Swap Turns**.
4. **M4 — `gemma4` Family + GPU-Chained External MTP (`Gemma-4-12b`)**: SWA-1024 + global attention, GeGLU, `gemma4` tokenizer & streaming parser, and GPU-chained `K=4` `gemma4-assistant` MTP drafting with in-place tail **KV Page** rollback.
5. **M5 — Lossless `Weight Pack` & `Expert-Streamed` MoEs (`Qwen3.6-35B-A3B`, `Gemma-4-26B-A4B`)**: `m1infer pack` + raw `.gguf` fallback, fused MoE top-k gather-GEMM, 4-thread `F_NOCACHE` `pread` + `MTLSharedEvent` overlap (**Prefill Staging Ring** + cached-first wave splitting), scan-resistant SLRU/TinyLFU **Expert Cache**, and live macOS memory-pressure trim-down.
6. **M6 — Full M1 16 GB Parity & Benchmark Gate**: Updated Tier-2 Python suite against [`docs/benchmarks/m1-16gb-baseline.json`](benchmarks/m1-16gb-baseline.json) validating all 4 models, rotation swaps, and zero swap growth.
7. **M7 (post-v1, `feat/qwen4exp`) — `qwen4exp` (`Qwen4-35B-A3B`)**: split-GGUF loading, hybrid SSM + full attention with 4-stream Hyper-Connections, `BF16` Sparse Attention Indexer, NVMe-streamed N-gram PLE table, 256-expert MoE, and the `nextn` MTP head (classified and loaded, not executed; speculative decode deferred). The close-out wires the bounded PLE cache into `serve` (`/status` `ple_cache`, memory-pressure trim, unload releases it), steps prefill chunks down under pressure (`2048→1024→512`) before returning `503`, and gates a full rotation including Qwen4 at `0.00 MiB` swap against the `Qwen4-35B-A3B` baseline rows in [`docs/benchmarks/m1-16gb-baseline.md`](benchmarks/m1-16gb-baseline.md).

---

## 12. Out of Scope (v1)

- Multimodal / vision inference (served by external engine; v1 provides clean unload/idle-evict coexistence only).
- Non-Apple-Silicon backends (CUDA, Vulkan, ROCm, x86 CPU), embeddings, audio/image generation, distributed serving, and multi-tenant continuous batching.
- Universal model-zoo support beyond the supported families (`qwen35`/`qwen35moe`, `gemma4`, and `qwen4exp` on `feat/qwen4exp`).
- ANE / CoreML cold-prefill backend (deferred to v2 behind the **Prefill Runner** seam).
- `Qwen3.6-35B-A3B` embedded `blk.40` SSM MTP rollback (the `qwen4exp` architecture that was formerly listed here is now covered on `feat/qwen4exp`).
- Speculative decoding through `qwen4exp`'s embedded `nextn` MTP head (the head is classified and bound, but only the trunk forward is implemented).
- GBNF grammar-constrained decoding (`response_format: json_schema` / forced `tool_choice` grammars; v1 supports `tool_choice: "auto" | "none"` and returns `400` on unsupported constrained grammars).
