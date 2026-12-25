# Research: Why `llama.cpp` and `bmoe` Outpace `m1infer` on Apple M1 Metal and MoE Streaming

- **Issue:** [#254](https://github.com/jdestef90/inference-engine/issues/254) (Parent Map [#253](https://github.com/jdestef90/inference-engine/issues/253))
- **Date:** 2026-12-25
- **Target Hardware:** Apple M1 (`Apple7` / G13, 8-core GPU, 1024 FP32 ALUs, **2.6 TFLOP/s** FP32 peak, **32 KiB** threadgroup memory/core, **68.25 GB/s** LPDDR4X unified memory bandwidth, 16 GiB RAM, ~2.4–3.0 GB/s NVMe `pread(F_NOCACHE)`)
- **Primary Sources Pinned:**
  - `m1infer` (`jdestef90/inference-engine` @ `281e1f9`)
  - `llama.cpp` (`ggml-org/llama.cpp` @ [`5090ef28`](https://github.com/ggml-org/llama.cpp/tree/5090ef2882aa8c665218b633b840ef48afd186c0))
  - `bmoe` (`Helldez/BigMoeOnEdge` @ [`2ff9086c`](https://github.com/Helldez/BigMoeOnEdge/tree/2ff9086c3ed04df300ea7ea0f4045193082deaf2))

---

## Executive Summary

Cross-engine Quiet Run measurements on Apple M1 16 GiB (`docs/benchmarks/cross-engine-matrix-2026-12-24.md:11-38`, updated with post-`#227`/`#218` numbers in `docs/benchmarks/moe-m1-gemv-opt.md:67-72` and `docs/benchmarks/qwen3next-dispatch-closeout.md:46-54`) show two structural performance gaps:

1. **MoE Decode (`bmoe` 1.4–1.9× faster despite equal or lower Expert Cache hit rates):**
   - **Core architectural surprise:** On Apple Silicon unified memory, `bmoe` **does not decode on the Metal GPU at all** — it computes decode on **ARM64 CPU cores** (`ggml-cpu` NEON) and uses Metal (`MTL0`) exclusively for wide prefill (`--prefill-device MTL0`). `bmoe` explicitly measured GPU-streamed decode on a 16 GB Apple Silicon laptop and rejected it because per-layer GPU→CPU router synchronization alone adds **~0.8 ms/layer (~33 ms/tok on 40 layers)**, dropping a 54 tok/s resident model to 18.6 tok/s on GPU vs **27.1 tok/s on CPU cores** ([`BigMoeOnEdge/docs/backends.md:185-199`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/backends.md#L185-L199)). `m1infer` pays this exact synchronization tax (`77.93` `waitUntilCompleted` waits/tok and `143.59` encoders/tok on 48-layer `Qwen3-Next-80B-A3B`, `docs/benchmarks/qwen3next-dispatch-closeout.md:71`).
   - Second, `bmoe` overlaps NVMe `pread()` with compute **per-expert and per-projection** via a ~25-line hook inside `ggml_compute_forward_mul_mat_id` ([`BigMoeOnEdge/docs/seam.md:77-122`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/seam.md#L77-L122)), whereas `m1infer` gates Wave 2 on a single **whole-layer** `MTLSharedEvent` that fires only after every slice of every missed expert completes (`src/core/expert_streamed.cpp:586-667`, exposing **42.8 ms/tok** of `event_wait` on `Qwen3-Next-80B-A3B`).
   - Third, `m1infer`'s `IQ4_XS`/`IQ3_S`/`IQ4_NL` MoE GEMV shaders achieve only **21–39 GB/s** (32–57% of M1 DRAM) because of constant-cache scalar LUT lookups and low K-iteration parallelism (`shaders/50_moe_gemm.metal:516-739`), whereas ARM64 NEON computes `IQ4_XS`/`IQ4_NL` 16-byte LUTs in a single `vqtbl1q_s8` instruction over `Q8_K` activations.
   - Fourth, `bmoe` pins dense weights (`mlock`) and uses Darwin volatile purgeable VM (`vm_purgable_control`) for its Expert Cache to prevent macOS from silently compressing cold cache pages (`2.0 GiB/s` compress / `1.3 GiB/s` decompress tax, [`BigMoeOnEdge/docs/cache-sizing.md:180-232`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/cache-sizing.md#L180-L232)).

2. **Dense Decode (`llama-server` 1.5–1.9× faster) and Prefill (`llama-server` 1.4–3.2× faster):**
   - **Immediate wiring bug (`n_splits = 1`):** `m1infer` already implemented split-K `fa_paged_q8_0` in `src/metal/paged_attention.mm:209-269` (~5× faster at `kv_len = 1024`), **but never wired it into any of the four main runners** (`gemma4_runner.cpp:321-325`, `qwen35_runner.cpp:403-409`, `qwen35moe_runner.cpp:378-380`, `gemma4moe_runner.cpp:327-329`). At medium tier (`n = 1024`, mean `kv_len ≈ 525`), this single omission accounts for **~96 ms/tok (~33%)** on `Gemma-4-12b`, **~15.6 ms/tok (~18%)** on `Qwen3.5-4B`, and **~65 ms/tok (~35%)** on `Gemma-4-26B-A4B`. Even with split-K enabled, `m1infer`'s scalar 1-byte-load `fa_paged_q8_0` lacks `llama.cpp`'s vectorized `half4` Q8_0 dequantization and GQA multi-query KV sharing ([`fa_vec_common.metal`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/fa_vec_common.metal#L53-L340)).
   - **Serial compute encoders + zero operator fusion:** `m1infer` uses `[cmd computeCommandEncoder]` (`MTLDispatchTypeSerial`, `src/metal/dense_kernels.mm:405`), draining the GPU pipeline across ~15–22 dispatches/layer (~864 serial dispatches/tok on 48-layer models). `llama.cpp` uses `MTLDispatchTypeConcurrent` + `ggml_mem_ranges` minimal barriers ([`ggml-metal-device.m:847-848`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/ggml-metal-device.m#L847-L848)) plus 10 fused kernels (`RMS_NORM+MUL`, `MUL_MAT+ADD`, `SSM_CONV+SILU`, `GDN+CPY`, `TOPK_MOE`, [`ggml-metal-fusion.h:34-46`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/ggml-metal-fusion.h#L34-L46)).
   - **Dense M=1 GEMV & GDN decode:** `encode_linear` routes M=1 decode through `15_gemv_batch.metal` (`src/metal/dense_kernels.mm:748`), incurring 32-register `acc[4][8]` pressure on `Q4_K`, 4× `x`-reloads on `Q8_0`, 1-row-per-simdgroup execution on `IQ4_NL`/`IQ3_S`/`gemv_multi_iq4_xs`, and ~42–47 GB/s on `Q5_K` (`Gemma-4-12b`) vs `llama.cpp`'s shift-free scaled-`y` `N_SG = 2` kernels ([`mul_mv.metal:1650-1850`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mv.metal#L1650-L1850)). Meanwhile, `m1infer`'s `gdn_chunk_scan` (`shaders/gated_delta_net.metal:95-227`) suffers 512-byte un-coalesced strided state reads, `s_reg[32]` register pressure, and 5 TG barriers per token vs `llama.cpp`'s transposed coalesced state, `ls[4]`, and 0 TG barriers ([`gated_delta_net.metal:43-203`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/gated_delta_net.metal#L43-L203)).
   - **Prefill GEMM occupancy bug + `M = 9..32` cliff:** `m1infer`'s `20_gemm.metal` stages **27.1 KiB** of FP32 threadgroup memory (capping M1's 32 KiB cores to **1 TG/core**, ~1.3–1.4 TFLOP/s), and its `#116` `half`-MMA experiment (`shaders/20_gemm.metal:933-990`) was a **false negative** caused by forgetting to alias `sc[4096]` (16.4 KiB) with `smem_h[4864]` (9.7 KiB), remaining stuck at 26.1 KiB (1 TG/core)! `llama.cpp`'s `kernel_mul_mm` uses `64×32×32` `half` staging (**6 KiB/TG → 4–5 TGs/core**, ~2.0 TFLOP/s, [`mul_mm.metal:57-235`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mm.metal#L57-L235)). For short prompts (`M = 13`), `m1infer` pads into `BM = 64` GEMM (80% waste, 5.7–8.4 GB/s), whereas `llama.cpp` uses a dedicated zero-smem few-row MMA kernel `kernel_mul_mv_mma` for `M ∈ [2..16]` ([`mul_mv_mma.metal`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mv_mma.metal)), explaining the **2.18–3.16× TTFT gap**.

---

## 1. Measured Gap Anatomy on Apple M1 (16 GiB)

All measurements are greedy (`temperature = 0.0`), `Q8_0` KV cache, single-engine AC power on the M1 16 GiB host (`docs/benchmarks/cross-engine-matrix-2026-12-24.md:3-34`). Note that `cross-engine-matrix-2026-12-24.md:7` measured the first five models with the Dec 22 binary (pre-`#227` MoE GEMV), while `Qwen3-Next-80B-A3B` used `HEAD`; post-`#227`/`#218` figures are shown alongside for an apples-to-apples view.

| Model | Residency Mode | Tier (`n`) | `m1infer` Decode (tok/s) | Ref Engine Decode (tok/s) | Decode Gap | `m1infer` Prefill / TTFT | Ref Prefill / TTFT | Expert Hit (`m1infer` vs `bmoe`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-4B** (`UD-Q4_K_XL`) | RAM-Resident | 1024 | 11.52 *(14.05 @ n=64)* | **17.54** (`llama-server`) | **1.52×** *(1.25× @ n=64)* | 22.84 tok/s (525 ms) | **49.86** tok/s (261 ms) | — |
| **Gemma-4-12b** (`UD-Q5_K_XL`) | RAM-Resident | 1024 | 3.41 *(5.07 @ n=64)* | **6.52** (`llama-server`) | **1.91×** *(1.29× @ n=64)* | 5.63 tok/s (2307 ms) | **17.77** tok/s (732 ms) | — |
| **Gemma-4-26B-A4B** (`IQ3_S/IQ4_NL`) | Expert-Streamed | 1024 | 5.45 *(8.20 @ n=32)* | **10.72** (`bmoe` 10 GiB) | **1.97×** | 4.53 tok/s (2649 ms) | **12.75** tok/s (1020 ms) | 0.97 vs 0.98 |
| **Qwen3.6-35B-A3B** (`IQ4_XS`) | Expert-Streamed | 1024 | 8.33 *(9.90 post-`#227` @ n=512)* | **15.73** (`bmoe` 10 GiB) | **1.89×** *(1.59× post-`#227`)* | 5.00 tok/s (2398 ms) | **13.68** tok/s (951 ms) | **0.97 vs 0.94** |
| **Qwen4-35B-A3B** (`UD-IQ4_NL`) | Expert-Streamed | 256 | 7.17 | **9.90** (`bmoe` 10 GiB) | **1.38×** | 4.16 tok/s (3125 ms) | **8.34** tok/s (1560 ms) | **0.93 vs 0.88** |
| **Qwen3-Next-80B-A3B** (`IQ4_XS`) | Expert-Streamed | 256 | 5.88 *(5.99 post-`#218`)* | **9.13** (`bmoe` 10 GiB) | **1.55×** *(1.52× post-`#218`)* | 3.31 tok/s (3625 ms) | **5.92** tok/s (2195 ms) | **0.87–0.89 vs 0.83** |

*Sources:* `docs/benchmarks/cross-engine-matrix-2026-12-24.md:11-34`, `docs/research/2026-12-23-qwen35-bucket.md:27`, `docs/research/2026-12-23-gemma12b-bucket.md:52`, `docs/benchmarks/moe-m1-gemv-opt.md:61,69`, `docs/benchmarks/qwen3next-dispatch-closeout.md:48-51`. Note that `llama-server` in `cross-engine-matrix-2026-12-24.md` ran plain greedy decode (no speculation), distinct from the speculative `9.6 tok/s` Gemma-4-12b row in `docs/benchmarks/m1-16gb-baseline.md:30-31`.

### Decomposed Time Budget of `m1infer` on `Qwen3-Next-80B-A3B` (`5.99 tok/s` = `166.9 ms/tok`, post-`#218`)

From `docs/benchmarks/qwen3next-dispatch-closeout.md:57-71, 90-94` (`48` layers = `36` GDN + `12` full attention, `512` experts, `top_k = 10`, `0.8891` hit rate):

| Stage Bucket | ms / tok | Share | What Runs Inside |
|---|---:|---:|---|
| `moe.L*.joined_attn` + `L0.attn` | **59.06** | **35.4%** | 36 GDN layers + 12 full-attention layers + dense QKV/O/gate/router/shared projections |
| `moe.L*.event_wait` | **42.80** | **25.6%** | Host-observed GPU stall waiting on whole-layer `MTLSharedEvent` after NVMe miss reads |
| `moe.L*.joined_moe` + `wave1` | **36.01** | **21.6%** | Routed `IQ4_XS` MoE GEMV (Wave 1 hits + Wave 2 misses) + miss-layer shared experts |
| `moe.tail` | **9.31** | **5.6%** | Last-layer deferred MoE/shared flush + final RMSNorm + `output.weight` (`151,936 × 2048`) LM head |
| `joined_gap` + `joined_shared` + `host_*` + residual | **~19.7** | **11.8%** | Command-buffer gaps, `host_lookup` (`0.92 ms`), `router_readback` (`0.31 ms`), `host_insert` (`0.21 ms`), CPU sync |
| **Total (`m1infer` raw GGUF)** | **166.9** | **100%** | **vs `bmoe` 10 GiB = `109.5 ms/tok` (`9.13 tok/s`) → `57.4 ms/tok` gap** |

---

## 2. Why `bmoe` Outpaces `m1infer` 1.4–1.9× on MoE Decode Despite Equal/Lower Expert Cache Hit Rates

### 2.1 Architectural Divergence: `bmoe` Decodes on ARM64 CPU Cores on Unified Memory, Eliminating Per-Layer Metal Sync

The single biggest discovery in this investigation is that **`bmoe` does not run MoE decode on the Metal GPU on Apple Silicon**.

- Primary documentation in `Helldez/BigMoeOnEdge` explicitly specifies the unified-memory split:
  - [`docs/platforms.md:77-81`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/platforms.md#L77-L81): *"The GPU expert cache... is only useful on discrete GPUs with a PCIe link. On unified memory it does not pay and the plan does not arm it: there the experts are computed on the cores, and the GPU takes the prefill."*
  - [`docs/backends.md:62`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/backends.md#L62) and [`docs/backends.md:85-91`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/backends.md#L85-L91): On Apple Silicon, `--prefill-device MTL0` offloads only wide prompt prefill to Metal, while decode executes on the CPU (`ggml-cpu`).
  - [`docs/npu-prefill.md:63-80`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/npu-prefill.md#L63-L80): Confirms the hybrid decode-on-CPU / prefill-on-`MTL0` execution plan.
  - Local telemetry confirms this exact behavior on our M1 host: `docs/benchmarks/cross-engine-matrix-2026-12-24.md:7` logged `load_avg_1m = 2.7–4.3` on every `bmoe` run from its multi-threaded CPU compute + I/O workers, and `docs/benchmarks/m1-16gb-baseline.md:39-41` shows `bmoe-cli --plan` selecting `prefill-device=MTL0` and `dense-weights=pinned`.

**Why CPU decode beats GPU-synced MoE decode on M1 (directly measured by `bmoe`):**

In [`BigMoeOnEdge/docs/backends.md:185-199`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/backends.md#L185-L199), `bmoe` benchmarked a 6 GB, 64-expert, 40-layer Qwen3.6-35B-A3B cut on a 16 GB Apple Silicon laptop across four decode modes:

| Mode (`bmoe` Apple Silicon 16 GB measurement) | Decode (tok/s) | Latency (ms/tok) |
|---|---:|---:|
| Resident all-GPU (`Metal`, no host router sync) | 54.0 | 18.5 |
| GPU with per-layer host router sync (`device cache`, no disk streaming, 77–88% hits) | 19.0 | 52.6 |
| Streamed through GPU device cache | 18.6 | 53.8 |
| **Streamed & computed on CPU cores (`ggml-cpu`)** | **27.1** | **36.9** |

`bmoe`'s own diagnosis ([`docs/backends.md:195-198`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/backends.md#L195-L198)):
> *"The device cache costs about 33 ms a token over the resident run, or 0.8 ms for each of the 40 layers. The cache reads every layer's selection on the host before it can upload, which synchronizes the device once per layer; on this machine that is the whole gap."*

**How this maps directly to `m1infer`:**
- `m1infer` synchronizes GPU↔CPU **at every single layer** to read back router top-K indices (`src/core/qwen35moe_runner.cpp:806-819`, `src/core/gemma4moe_runner.cpp:415-427`).
- On every layer that misses at least one expert (~30–40 of 48 layers per token on `Qwen3-Next-80B-A3B` at 0.89 hit rate, since `P(0 misses in layer) = 0.89^10 = 0.31`, and `P(0 misses across 480 slots) ≈ 10^-25` so `deferred_miss_decode` almost never triggers), `m1infer` issues a **second** synchronous host wait `wait_completed_gpu_ms(cmd1)` (`src/core/qwen35moe_runner.cpp:1336`).
- Result: **`77.93` `waitUntilCompleted` stalls and `143.59` encoders per token** on `Qwen3-Next-80B-A3B` (`docs/benchmarks/qwen3next-dispatch-closeout.md:71`). Each GPU↔CPU round-trip (~0.3–0.6 ms of Metal command-buffer commit/wake/schedule jitter + pipeline drain across 48 layers) injects **~15–25 ms/tok** of pure synchronization overhead that CPU decode completely avoids!
- Note also the architectural trade-off: `bmoe`'s CPU decode is bounded by M1 CPU memory bandwidth (~50–55 GB/s across 4P cores vs ~58–61 GB/s on the 8-core GPU), so if a GPU path eliminates per-layer host synchronization (via GPU-resident Expert Cache lookup or speculative multi-token batching), GPU still has a higher theoretical ceiling (**54 tok/s vs 27 tok/s** when resident). The gap exists specifically because **per-layer host sync forfeits the GPU's advantage while keeping its dispatch latency**.

### 2.2 Per-Expert Fine-Grained I/O–Compute Overlap vs `m1infer`'s Whole-Layer `MTLSharedEvent` Barrier

Even when two engines have the **exact same NVMe read volume** (or `bmoe` reads *more* bytes due to a lower hit rate: 0.83 vs 0.89 on `Qwen3-Next-80B-A3B` = ~82 vs ~53 missed experts/tok!), how I/O overlaps with compute determines exposed latency:

- **What `bmoe` does ([`docs/seam.md:77-122`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/seam.md#L77-L122), [`core/src/moe/expert_stream_io.cpp:25,98-115,317-498`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/core/src/moe/expert_stream_io.cpp#L317-L498), [`core/src/io/pio_file.cpp:62-85`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/core/src/io/pio_file.cpp#L62-L85)):**
  1. Patches ~25 lines into `ggml-cpu` (`ggml_cpu_set_expert_ready_hook`) invoked **per expert** inside `ggml_compute_forward_mul_mat_id`, with **no threadpool barrier inside the expert loop** (`docs/seam.md:77-92`).
  2. `load_layer_async` splits each expert's projections (gate/up/down) into independent `pread(F_NOCACHE)` I/O jobs and publishes the **first projection wave immediately** before even committing the remaining projections' pages (`expert_stream_io.cpp:428-456`).
  3. Compute threads immediately execute all resident (cache-hit) experts **and** begin computing each missed expert the microsecond its individual projection finishes reading — polling `k_ready_spin = 256` iterations before falling back to a condition variable (`expert_stream_io.cpp:25, 98-115`).
  4. In addition, `bmoe` has an optional route-ahead prefetcher (`core/src/moe/router_route_ahead.cpp`) that projects the current hidden state through layer `L+1`'s router to start NVMe reads earlier, overlapping layer `L`'s compute with layer `L+1`'s disk I/O.

- **What `m1infer` does (`src/core/qwen35moe_runner.cpp:1281-1390`, `src/core/expert_streamed.cpp:586-667`):**
  1. `m1infer` splits a miss layer into only **two coarse waves**: Wave 1 (shared expert + cached experts, ~0.57 ms/miss-layer) and Wave 2 (all missed experts).
  2. `ExpertStreamer::submit_expert_loads` (`src/core/expert_streamed.cpp:586-667`) attaches a **single batch-wide completion callback** (`batch.set_on_complete`) that signals `MTLSharedEvent` only after **every single slice of every missed expert in the layer** has finished `pread()`.
  3. On `Qwen3-Next-80B-A3B` (`L0` misses 4–10 experts = `2.8–6.8 ms` I/O; median miss layer = `1.74 ms`), Wave 1 finishes in `0.57 ms` and then the GPU sits **completely idle for the remaining `1.17–6.2 ms`** waiting on the last byte of the last missed expert (`42.8 ms/tok` exposed `event_wait`, `docs/benchmarks/qwen3next-dispatch-closeout.md:38-42, 60`).
  4. Worse, `m1infer` cannot begin layer `L+1`'s attention or prefetching until layer `L`'s Wave 2 finishes and synchronizes, because `m1infer` executes layer `L`'s Wave 2 + layer `L+1`'s attention inside a joined command buffer that only starts after `MTLSharedEvent` fires (`src/core/qwen35moe_runner.cpp:1349-1370`).

### 2.3 MoE Kernel Efficiency: `m1infer` GPU `IQ4_XS`/`IQ3_S`/`IQ4_NL` (21–39 GB/s) vs ARM64 NEON `vqtbl1q_s8`

Even on pure compute (`joined_moe + wave1 = 36.0 ms/tok` on `Qwen3-Next-80B-A3B`), `m1infer`'s MoE decode GEMV leaves nearly half of M1's memory bandwidth unused on the exact quants used by all four MoE models (`docs/benchmarks/moe-m1-gemv-opt.md:38-49`):

| Shape (`E/top_k`, `d_model × d_ff`) | Quant | `m1infer` `gu` (GB/s) | `m1infer` `dn` (GB/s) | % of M1 68.25 GB/s |
|---|---|---:|---:|---:|
| `512/10` (`2048×512`) | `Q8_0` | **59.91** | **57.50** | **84–88%** (near ceiling) |
| `512/10` (`2048×512`) | `IQ4_NL` | 39.52 | 37.85 | 55–58% |
| `512/10` (`2048×512`) | `IQ4_XS` | 34.03 | 35.96 | 50–53% |
| `512/10` (`2048×512`) | `IQ3_S` | 25.26 | 26.93 | 37–39% |
| `128/8` (`2816×704`) | `IQ3_S / IQ4_NL` | 31.04 | 35.72 | 45–52% |

**Why `IQ4_XS`/`IQ3_S`/`IQ4_NL` stall on M1 GPU in `shaders/50_moe_gemm.metal:516-739`:**
- **Scalar constant-cache LUT bottleneck (`50_moe_gemm.metal:516-556`):** `IQ4_XS` (`case 6u`) executes 8 separate scalar `kvalues_iq4nl_f[nibble]` constant-cache table lookups per row × 4 rows = **32 scalar LUT lookups per thread per block**, plus FP32 conversions and `float4` dots. `llama.cpp`'s `kernel_mul_mv_iq4_xs_f32` ([`mul_mv.metal:3104`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mv.metal#L3104)) stages `kvalues_iq4nl` into threadgroup memory (`sh_kvalues_iq4nl`) and pairs low/high nibbles using `half4` arithmetic; on M1 CPU (`ggml-cpu`), ARM64 NEON executes a 16-entry 8-bit table lookup for 16 nibbles in **a single `vqtbl1q_s8` instruction** followed by `vdotq_s32` against `Q8_K`-quantized activations — eliminating floating-point dequant overhead completely!
- **Tiny K-loop & serial `top_k` loop in `moe_down_reduce_gemv` (`50_moe_gemm.metal:697-739`):** For `d_ff_exp = 512` (`Qwen3.6`, `Qwen3-Next`), `nb = 512 / 256 = 2` superblocks per expert! Each threadgroup in `moe_down_reduce_gemv` loops **serially** over `k_idx = 0..top_k-1` (`8` or `10` experts) with only 2 K-iterations per expert, switching expert base pointers and `slot_table` indirections every 2 blocks while dispatching only `ceil_div(2048, 16) = 128` TGs across the GPU.
- **Sequential gate-then-up in `moe_gate_up_gemv` (`50_moe_gemm.metal:651-693`):** Reads `x` twice per row-group (`moe_gemv_4rows(w_gate)` then `moe_gemv_4rows(w_up)`), and for `d_ff_exp = 512` dispatches `32 × 10 = 320` TGs with `nb = 8` superblocks each.

### 2.4 macOS Memory Management: Pinned Dense Weights + Darwin Volatile Purgeable Cache

On 16 GiB macOS, anonymous unpinned buffers (like a large Expert Cache) trigger the macOS memory compressor silently long before `vm.swapusage` moves.

- [`BigMoeOnEdge/docs/cache-sizing.md:180-232`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/cache-sizing.md#L180-L232) measured macOS's compressor on Apple Silicon at **~2.0 GiB/s compress / ~1.3 GiB/s decompress**, causing unpinned runs to collapse from **`18.2–18.3 tok/s` down to `7.2–7.4 tok/s`**!
- `bmoe` avoids this via two OS primitives (`cache-sizing.md:195-225`):
  1. **`mlock` on dense/shared/attention/router weights** (`--dense-weights pinned`) so resident non-expert tensors are never compressed or paged out.
  2. **Darwin volatile purgeable VM (`vm_purgable_control` / `VM_PURGABLE_VOLATILE`, `--cache-discard`)** for the Expert Cache, instructing XNU to cleanly discard cold expert pages under memory pressure rather than burning CPU/DRAM bandwidth compressing them.
- In `m1infer`, Expert Cache slabs are allocated as Metal `MTLStorageModeShared` buffers without Darwin purgeable hints or `mlock` on dense weights; under 10+ GiB residency on 16 GiB RAM (e.g., `Gemma-4-12b` rep 1 `+97.9 MiB` swap in `cross-engine-matrix-2026-12-24.md:17`), XNU memory pressure can compress hot dense weights or inactive cache slabs.

### 2.5 Unwired Split-K FlashAttention Also Hurts Three of the Four MoEs

`Gemma-4-26B-A4B` has **30 full/SWA attention layers**, `Qwen3-Next-80B-A3B` has **12 full-attention layers**, and `Qwen3.6-35B-A3B` has **10 full-attention layers** — all running `fa_paged_q8_0` with `n_splits = 1` (Section 3.1). On `Gemma-4-26B-A4B`, decode dropped from **`8.20 tok/s`** (`122 ms/tok` at `n = 32`, `docs/benchmarks/moe-m1-gemv-opt.md:61`) to **`5.36–5.45 tok/s`** (`183–186 ms/tok` at `n = 1024`, `docs/benchmarks/cross-engine-matrix-2026-12-24.md:19-20`) — a **~65 ms/tok regression** at `n = 1024` driven directly by unsplit scalar attention!

---

## 3. Why `llama-server` Outpaces `m1infer` 1.5–1.9× on Dense Decode and 1.4–3.2× on Prefill

### 3.1 Smoking Gun #1: Unsplit Scalar `fa_paged_q8_0` (`n_splits = 1` Bug in All 4 Main Runners)

In `src/metal/paged_attention.mm:209-214`, `m1infer`'s own source comment explicitly documents the performance cliff of unsplit `fa_paged_q8_0`:
> *"the scalar decode kernel is ~1.0 ms at kv_len=256, ~4.8 ms at 1024 and ~8.6 ms at 2048... a 8-way split measured ~0.9 ms at kv_len=1024."*

**However, a codebase-wide audit reveals that ONLY `src/core/qwen4exp_attention.cpp:410-429` ever passes `split_partials` and `n_splits > 1`!** All four production runners omit `split_partials` / `n_splits` and silently execute `n_splits = 1`:
- `src/core/gemma4_runner.cpp:321-325` (**48 attention layers**!)
- `src/core/qwen35_runner.cpp:403-409` (**8 full-attention layers**)
- `src/core/qwen35moe_runner.cpp:378-380` (**10–12 full-attention layers**)
- `src/core/gemma4moe_runner.cpp:327-329` (**30 attention layers**!)

**Why the `fa_paged_q8_0` shader itself (`shaders/flash_attention.metal:121-219`) is slow even before split-K:**
1. **Severe under-occupancy (`n_splits = 1`):** Dispatches only `n_q_heads` (8–16) simdgroups total across the 8-core M1 GPU (~1–2 simdgroups/core = **~6% GPU occupancy**).
2. **Scalar 1-byte DRAM loads (`flash_attention.metal:170-200`):** Inside `for (t = t_start; t < t_stop; ++t)`, each lane reads K and V one byte at a time (`*(device const char*)(k_pages + blk + 2 + lane)`), issues a `simd_sum` reduction **every single KV token**, and evaluates two `exp()` calls per token.
3. **Zero GQA KV-head sharing:** Each query head independently reloads the shared K/V cache from DRAM (`gqa_ratio = 4–16×` redundant KV bandwidth).

**Exact measured impact in `cross-engine-matrix-2026-12-24.md` (`n = 1024`, mean `kv_len ≈ 525`):**
- **`Gemma-4-12b` (48 attn layers):** Short-context decode is **5.07 tok/s** (`197.2 ms/tok` at `n = 64`, `docs/research/2026-12-23-gemma12b-bucket.md:52`), collapsing to **3.41 tok/s** (`293.3 ms/tok` at `n = 1024`) → **`+96.1 ms/tok` (32.8% of total decode time!)** purely from unsplit `fa_paged_q8_0` (`48 layers × ~2.0 ms/layer` at `kv_len ≈ 525`). Fixing this single bug lifts `Gemma-4-12b` at `n = 1024` from **3.41 → ~4.8–5.0 tok/s (+45%)** immediately!
- **`Qwen3.5-4B` (8 attn layers):** Short-context decode is **14.05 tok/s** (`71.2 ms/tok` at `n = 64`, `docs/research/2026-12-23-qwen35-bucket.md:27`), dropping to **11.52 tok/s** (`86.8 ms/tok` at `n = 1024`) → **`+15.6 ms/tok` (18.0% of total decode time!)** (`8 layers × ~2.0 ms/layer`).
- **`Gemma-4-26B-A4B` (30 attn layers):** Drops from **8.20 tok/s** (`122 ms/tok` at `n = 32`) to **5.36–5.45 tok/s** (`183–186 ms/tok` at `n = 1024`) → **`~65 ms/tok` (~35% of total decode time!)**.

**What `llama.cpp` does instead ([`kernels/fa_vec_q8_0.metal`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/fa_vec_q8_0.metal), [`kernels/fa_vec_common.metal:53-340`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/fa_vec_common.metal#L53-L340)):**
- **Split-K (`NWG` workgroups/head)** + **multi-simdgroup workgroups (`NSG`)** processing **`C = 32` KV tokens per chunk** (amortizing `simd_sum` and `exp()` over 32 tokens instead of 1).
- **Vectorized 4-element `dequantize_q8_0_t4`** into `half4` registers (`k4_t` vector loads, `fa_vec_common.metal:334-340`).
- **GQA multi-query sharing (`Q = 1, 2, 4` queries per threadgroup)** reusing loaded K/V chunks across multiple Q heads in registers/shared memory, cutting KV DRAM traffic by `2–4×`.

---

### 3.2 Smoking Gun #2: Serial Metal Compute Encoders (`MTLDispatchTypeSerial`) + Zero Operator Fusion (Explaining Short-Context Gaps & `joined_attn = 59.1 ms/tok`)

Even at short context (`n = 64`), `llama-server` still outpaces `m1infer` by **1.25× on `Qwen3.5-4B`** (`17.54` vs `14.05 tok/s`) and **1.29× on `Gemma-4-12b`** (`6.52` vs `5.07 tok/s`), and `m1infer`'s `joined_attn` on `Qwen3-Next-80B-A3B` burns **`59.1 ms/tok`**.

1. **Serial vs Concurrent Compute Encoders:**
   - `m1infer` creates every compute encoder as **serial**: `[cmd computeCommandEncoder]` (`src/metal/dense_kernels.mm:405`). Metal's serial encoder implicitly inserts a full pipeline barrier between **every** `dispatchThreadgroups` call.
   - `llama.cpp` creates **concurrent** compute encoders: `[cmd_buf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]` ([`ggml-metal-device.m:847-848`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/ggml-metal-device.m#L847-L848)) paired with an interval-based hazard tracker `ggml_mem_ranges` ([`ggml-metal-ops.cpp:48, 166-184, 241`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/ggml-metal-ops.cpp#L166-L241)) that emits `memoryBarrierWithScope:MTLBarrierScopeBuffers` **only** when a kernel reads a buffer range written since the last barrier.
   - **Concrete impact on `m1infer`:** Every decoder layer executes **15–22 serial dispatches**, many of which launch only **1 to 8 threadgroups** on the 8-core M1 GPU (leaving 50–87.5% of the GPU completely idle during every tiny dispatch plus ~10–25 µs of pipeline drain/launch bubble):
     - `rmsnorm` at `M = 1` → **1 TG total** (7 of 8 cores idle!)
     - `ssm_ba` (`N = 64`) → **4–8 TGs**
     - `shexp_gate_inp` (`N = 1` scalar gate!) → **1 TG**
     - `router` (`N = 512`) → **32 TGs**
     - `moe_router_finalize` → **1 thread on 1 TG!**
     - Independent sibling ops (`attn_q` / `attn_k` / `attn_v`; `ffn_gate` / `ffn_up`; `attn_qkv` / `attn_gate` / `ssm_ba`; `router` / `shexp_gate_inp`; `rmsnorm(Q)` / `rmsnorm(K)`; `rope(Q)` / `rope(K)`) are serialized one after another instead of overlapping across all 8 GPU cores!
   - Across 48 layers × ~18 dispatches/layer = **~864 serial dispatches/token**, pipeline drain + low-occupancy tails burn **~12–20 ms/tok** on 48-layer models (`Gemma-4-12b`, `Qwen3-Next-80B-A3B` `joined_attn`).
   - Note: `m1infer` has an `encode_linear_multi` helper (`src/metal/dense_kernels.mm:757-833`) to batch independent projections, **but it is never called in `Qwen35PrefillRunner` or `Gemma4PrefillRunner`** (`src/core/qwen35_runner.cpp:325-328, 353-355, 444-445`; `src/core/gemma4_runner.cpp:278-282, 335-336`), only supports `Q8_0` and `IQ4_XS` (not `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL`), and its `gemv_multi_iq4_xs` (`shaders/15_gemv_batch.metal:1338-1394`) drops from 4 rows/simdgroup back to **1 row/simdgroup** (~36 GB/s instead of ~58 GB/s)!

2. **Missing Operator Fusions:**
   - `llama.cpp` fuses 10 hot decode patterns at graph-encode time ([`ggml-metal-fusion.h:34-46`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/ggml-metal-fusion.h#L34-L46)):
     - `RMS_NORM + MUL` (and `+ ADD`), `ADD_CHAIN` (up to 7 residual adds in one kernel), `MUL_MAT + ADD` (fuses residual store directly into `o_proj`/`down_proj` GEMV!), `SSM_CONV + SILU`, `GATED_DELTA_NET + CPY` (fuses recurrent state writeback), `TOPK_MOE`, and `MOE_REDUCE`.
   - `m1infer` dispatches `rmsnorm`, `residual_add`, `deinterleave_q_gate`, `sigmoid_mul`, `ssm_conv1d`, `gdn_chunk_scan`, `router`, `topk`, and `moe_router_finalize` as separate serial dispatches with intermediate scratch round-trips.

---

### 3.3 Dense M=1 GEMV & LM Head (`output.weight` / `moe.tail`)

At `M = 1`, `src/metal/dense_kernels.mm:748` routes `encode_linear` through `shaders/15_gemv_batch.metal` (rather than `10_gemv.metal`) to keep bit-identity with MTP verification. Inspecting `shaders/15_gemv_batch.metal` vs `llama.cpp`'s [`kernels/mul_mv.metal`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mv.metal) exposes four concrete bandwidth leaks:

1. **`Q4_K` M=1 (`15_gemv_batch.metal:398-515`):** Allocates **`float acc[4][8]` (32 FP32 accumulator registers!)** and runs an 8-way `if (M > m)` macro inside the inner K-loop with `#pragma clang fp contract(off)`. By contrast, `llama.cpp`'s `kernel_mul_mv_q4_K_f32` ([`mul_mv.metal:1650-1736`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mv.metal#L1650-L1736)) uses `N_SG = 2` (64 threads/TG for lower register pressure & higher occupancy), `N_R0_Q4_K = 2`, and a **bit-shift-free scaled-`y` dot trick** (avoiding right-shifting high nibbles inside the inner loop by multiplying by `1/16` outside).
2. **`Q5_K` M=1 (`15_gemv_batch.metal:683-734`):** Drives `Gemma-4-12b` (`UD-Q5_K_XL`), achieving only **46.9 GB/s isolated** (`docs/benchmarks/small-m-gemv-budget.md:50`) and **~42 GB/s end-to-end** (`docs/research/2026-12-23-gemma12b-bucket.md:108`) vs M1's **~58–61 GB/s** practical GPU ceiling. `llama.cpp`'s `kernel_mul_mv_q5_K_f32_rg_impl` ([`mul_mv.metal:1751-1850`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mv.metal#L1751-L1850)) eliminates bit-shifts via scaled-`y` (`1/16`, `1/256`) and row-group tuning (`N_SG = 2`, `N_R0_Q5_K = 1`). Closing `42 → 56 GB/s` on `Gemma-4-12b`'s ~8.6 GiB weights saves **~45 ms/tok** (lifting short-context decode from `5.07 → ~6.6 tok/s`, matching `llama-server`'s `6.52 tok/s`!).
3. **`Q8_0` M=1 (`15_gemv_batch.metal:260-280`):** Inside the `Q8_ROW` macro, `x` is reloaded **4 separate times per block** (once per output row) instead of once and reused across all 4 rows.
4. **`IQ4_NL` (`15_gemv_batch.metal:1156-1199`) & `IQ3_S` (`15_gemv_batch.metal:1201-1258`):** Run **1 row per simdgroup** (zero `x` sharing across rows) with scalar sign math `1.0f - 2.0f * float(bit)` inside the inner loop.
5. **LM Head (`moe.tail` / `decode.lm_head`):**
   - On `Qwen3-Next-80B-A3B` (`vocab = 151,936 × 2048`; `output.weight` is ~255 MB at `Q6_K` or ~331 MB at `Q8_0`), `moe.tail` measures **`9.31 ms/tok`** (`docs/benchmarks/qwen3next-dispatch-closeout.md:63`), which covers the last layer's deferred MoE/shared-expert flush plus final RMSNorm and the LM head projection (`docs/research/2026-12-23-qwen3next-bucket.md:68`). At M1's ~60 GB/s ceiling, the LM head itself floors at ~4.3–5.5 ms/tok, leaving **~1.5–2.5 ms/tok** of GEMV + norm-fusion headroom inside `moe.tail`.
   - On `Gemma-4-12b` (`vocab = 262,144 × 3840`, `Q5_K`/`Q6_K` ≈ `680–825 MB`), `decode.lm_head` measures **`16.3 ms/tok`** (`245.1 ms / 15 tokens`, `docs/research/2026-12-23-gemma12b-bucket.md:92`), sitting at ~42–50 GB/s; lifting `Q5_K`/`Q6_K` GEMV to ~58 GB/s saves **~3–4 ms/tok**.

---

### 3.4 GatedDeltaNet (GDN) Decode Kernel (`shaders/gated_delta_net.metal` vs `llama.cpp`)

Hybrid Qwen models (`Qwen3.5-4B` = 24 GDN layers; `Qwen3.6-35B-A3B` = 30 GDN layers; `Qwen3-Next-80B-A3B` = 36 GDN layers) run `gdn_chunk_scan` (`shaders/gated_delta_net.metal:95-227`) every decode token. Comparing it side by side with `llama.cpp`'s [`kernels/gated_delta_net.metal:43-203`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/gated_delta_net.metal#L43-L203):

| Property | `m1infer` `gdn_chunk_scan` (`gated_delta_net.metal:95-227`) | `llama.cpp` `kernel_gated_delta_net_impl` (`gated_delta_net.metal:43-203`) |
|---|---|---|
| **State layout & coalescing** | `[vh, i, j]`; thread `(j=tid>>2, q=tid&3)` loops `ii=0..31` reading `ssm_base + (i_start+ii)*128 + j` → **512-byte stride per thread** & 4 adjacent threads hit **16 KiB-apart rows** (un-coalesced!) | **Transposed** `M[i20][is] = S[is][i20]`; contiguous across `tx = 0..31` → **100% coalesced bursts** |
| **Register pressure / thread** | **`float s_reg[32]`** (32 FP32 state regs + locals → severe spill/occupancy drop) | **`float ls[4]`** (`NSG = 4` floats/thread → **8× lower register pressure!**) |
| **Parallelism / Occupancy** | Only `n_v_heads = 32` TGs of 512 threads (16 simdgroups/TG) | `(S_v / 4, n_v_heads, B)` = **`32 × 32 = 1024` simdgroups** (full occupancy) |
| **Synchronization** | **5 `threadgroup_barrier`s** per token | **0 `threadgroup_barrier`s** (pure `simd_sum` reductions) |
| **State writeback & conv** | Separate `ssm_conv1d` + `gdn_chunk_scan` serial dispatches | Fuses `SSM_CONV + SILU` and `GDN + CPY` (`GGML_METAL_FUSION_GDN_CACHE`) |

**M1 bandwidth ceiling math:**
- For `n_v_heads = 32`, `d_head = 128`, FP32 state = `32 × 128 × 128 × 4 B = 2.0 MiB` read + `2.0 MiB` write = **4.0 MiB/layer**.
- On `Qwen3-Next-80B-A3B` (36 GDN layers = `144 MiB/tok`): M1 ceiling at 60 GB/s = **`2.4 ms/tok`**, vs `m1infer`'s measured `0.110 ms/layer × 36 = 4.0 ms/tok` isolated (`docs/research/2026-12-23-qwen35-bucket.md:92`) plus conv1d, L2-norm, gate/beta projections, and ~7 serial dispatch bubbles/layer (**~6–9 ms/tok** total GDN savings inside `joined_attn`!).
- On `Qwen3.5-4B` (24 GDN layers = `96 MiB/tok`): `1.6 ms/tok` ceiling vs `2.6 ms/tok` kernel + serial bubbles (~4–5 ms/tok savings).

---

### 3.5 Prefill GEMM (`20_gemm.metal` Occupancy Bug) & Short-Prompt Cliff (`M = 9..32`)

Prefill shows **two distinct gaps**: `1.36–1.53×` at wide prompts (`M = 1024`), and **`2.18–3.16×`** at short prompts (`M = 13` in `cross-engine-matrix-2026-12-24.md`: `22.8 vs 49.9 tok/s` on `Qwen3.5-4B`, `5.6 vs 17.8 tok/s` on `Gemma-4-12b`).

#### A. Large-M Prefill (`M ≥ 64`): 27 KiB Float Staging Caps M1 to 1 TG/Core — and `#116` Half-MMA Had an Aliasing Bug

- **`m1infer` (`shaders/20_gemm.metal:22-35, 431-558`):**
  - Tile: `128 × 64 × 32`, **512 threads (16 simdgroups/TG)**.
  - Shared memory: `sa[32][136]` (`17,408 B`) + `sb[32][72]` (`9,216 B`) = **`26,624–27,136 B` (27 KiB)** of `threadgroup float`. Because each Apple M1 GPU core has **32 KiB** of threadgroup memory, this restricts residency to **strictly 1 threadgroup per core**!
  - Uses FP32 `simdgroup_float8x8 × simdgroup_float8x8`, **2 `threadgroup_barrier`s per K-step**, and a 2-pass shared-memory epilogue with **4 additional barriers** (`gemm_epilogue`, `20_gemm.metal:464-503`).
  - Measured throughput: **`1.25–1.44 TFLOP/s`** (~50–55% of M1's 2.6 TFLOP/s peak, `docs/research/2026-12-23-qwen35-bucket.md:79`, `docs/benchmarks/gemm-throughput.md:1-60`).
- **Why `#116` `gemm_q8_0_half_mma` (`shaders/20_gemm.metal:933-990`) regressed 10% (False Negative!):**
  - Lines `948` and `951` declare **both** `threadgroup half smem_h[4864]` (`9,728 B`) **and** `threadgroup float sc[4096]` (`16,384 B`) as **separate non-aliased arrays** = **`26,112 B` (26.1 KiB/TG)**! It never broke the 16 KiB barrier, so occupancy stayed stuck at **1 TG/core** while keeping 2 barriers/K-step, unswizzled strides (`40`/`72`), and the shared-memory epilogue!
- **What `llama.cpp` does (`kernel_mul_mm`, [`kernels/mul_mm.metal:57-235`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mm.metal#L57-L235), [`ggml-metal-device.cpp:1097-1107`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/ggml-metal-device.cpp#L1097-L1107)):**
  - Tile: **`64 × 32 × 32`**, only **4 simdgroups (128 threads/TG)**.
  - **`half` staging (`prec_f16` default): ONLY `6,144 B` (6 KiB) threadgroup memory** (`sa` 4096 B + `sb` 2048 B) → **4–5 concurrent threadgroups per M1 32 KiB core!**
  - **Swizzled 8×8 layout** (`64*ib + 8*ly + lx`, stride 8 → zero shared-memory bank conflicts).
  - **`simdgroup_half8x8 × simdgroup_half8x8 → simdgroup_float8x8`** with explicit **`simdgroup_barrier(mem_flags::mem_none)`** load/MMA burst hints (`mul_mm.metal:203, 209, 215`).
  - **1 `threadgroup_barrier` per K-step** (instead of 2), and **direct `simdgroup_store` to device memory** when aligned (`mul_mm.metal:226-235`, 0 epilogue barriers/smem).
  - Achieves **~2.0 TFLOP/s (~77% of M1 peak)** → **~1.4–1.5×** faster large-M prefill.

#### B. Short-Prompt Prefill (`M = 9..32`): `BM = 64` Padding Cliff vs `llama.cpp` `kernel_mul_mv_mma`

- In `m1infer` (`src/metal/dense_kernels.mm:620, 663, 748`), any `M > 8` or `prefill_math == true` dispatches `encode_gemm` with `BM = 64`. At `M = 13` (the prompt in `cross-engine-matrix-2026-12-24.md`), **80% of every 64-row tile is zero-padded waste**, and `docs/benchmarks/gemm-throughput.md:64-70` measured `m1infer`'s GEMM at `M = 8` achieving only **`5.7–8.4 GB/s` (`0.16 TFLOP/s`) — 8× below DRAM bandwidth!**
- In `llama.cpp` ([`ggml-metal-common.cpp:52-165`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/ggml-metal-common.cpp#L52-L165), [`ggml-metal-ops.cpp:1996-2021, 2857`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/ggml-metal-ops.cpp#L1996-L2021), [`kernels/mul_mv_mma.metal`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mv_mma.metal)):
  - For **`M ∈ [2..16]`**, `llama.cpp` dispatches a dedicated **few-row MMA kernel (`kernel_mul_mv_mma`)** with `8×8` simdgroup MMA tiles (`RT = 1` for `M ≤ 8`, `RT = 2` for `M = 9..16`), **zero shared memory in the K loop**, full DRAM bandwidth saturation, and fused `MUL_MAT + ADD` residual output.
  - Above `M = 16`, `kernel_mul_mm` uses `NR1 = 32` (half of `m1infer`'s `BM = 64`), cutting short-prompt tile waste in half again.
- This directly explains why `llama-server` beats `m1infer` by **2.18× on `Qwen3.5-4B` (`M = 13`)** and **3.16× on `Gemma-4-12b` (`M = 13`)** — and why `m1infer`'s MTP speculative verification (`M = 2..8`) also benefits directly from a `mul_mv_mma` kernel!

---

## 4. Ranked Concrete Missing Mechanisms (by M1 Bandwidth / Latency Ceiling)

| Rank | Mechanism | Target Model(s) & Stage(s) | Current `m1infer` Cost | M1 Ceiling / Expected Gain | Effort | Primary Source(s) |
|---:|---|---|---|---|---|---|
| **1** | **Wire split-K `fa_paged_q8_0` (`n_splits > 1`) into all 4 runners + vectorize `Q8_0` (`half4` + `C=32` + GQA sharing)** | All 4 main runners (`Gemma-4-12b`, `Gemma-4-26B`, `Qwen3.5-4B`, `Qwen3.6/Next`) — decode at `kv_len ≥ 256` | **~96 ms/tok** (`Gemma-4-12b`), **~65 ms/tok** (`Gemma-4-26B`), **~15.6 ms/tok** (`Qwen3.5-4B`) at `n=1024` | **−75 to −85 ms/tok** on `Gemma-4-12b` (+40–45% instant lift from wiring alone!), **−50 ms/tok** on `Gemma-4-26B`, **−12 ms/tok** on `Qwen3.5-4B` | **Low** (wiring) / **Med** (vectorized `fa_vec`) | `src/metal/paged_attention.mm:209-269`, `src/core/gemma4_runner.cpp:321-325`, `src/core/gemma4moe_runner.cpp:327-329`, `src/core/qwen35_runner.cpp:403-409`, `src/core/qwen35moe_runner.cpp:378-380`, [`llama.cpp` `fa_vec_common.metal:53-340`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/fa_vec_common.metal#L53-L340) |
| **2** | **Eliminate per-layer GPU↔CPU sync + per-expert I/O overlap (or hybrid CPU decode mode for Expert-Streamed MoE)** | All 4 Expert-Streamed MoEs (`event_wait` + `waits_per_token = 77.9` + `joined_gap`) | **42.8 ms/tok** exposed `event_wait` + **~15–25 ms/tok** per-layer GPU↔CPU sync on `Qwen3-Next` | **−25 to −45 ms/tok** on `Qwen3-Next` (`5.99 → ~8.5–9.5 tok/s`); **−30 to −40 ms/tok** on `Qwen3.6` (`9.9 → ~14–16 tok/s`) | **High** | [`BigMoeOnEdge/docs/backends.md:185-199`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/backends.md#L185-L199), [`docs/seam.md:77-122`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/seam.md#L77-L122), [`expert_stream_io.cpp:317-498`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/core/src/moe/expert_stream_io.cpp#L317-L498), `src/core/qwen35moe_runner.cpp:806-819,1281-1390`, `src/core/expert_streamed.cpp:586-667` |
| **3** | **Switch to `MTLDispatchTypeConcurrent` + minimal `MTLBarrierScopeBuffers` + core op fusions (`RMSNorm+Mul`, `MatMul+Add`, `SSMConv+SiLU`)** | All models — especially 48-layer `Qwen3-Next` (`joined_attn = 59.1 ms/tok`) and `Gemma-4-12b` | **~12–20 ms/tok** of serial dispatch drain & 1-TG kernel bubbles across ~864 serial dispatches/tok | **−12 to −20 ms/tok** on 48-layer models; **−6 to −10 ms/tok** on 32-layer models | **Med** | `src/metal/dense_kernels.mm:405`, [`ggml-metal-device.m:847-848`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/ggml-metal-device.m#L847-L848), [`ggml-metal-ops.cpp:166-241`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/ggml-metal-ops.cpp#L166-L241), [`ggml-metal-fusion.h:34-46`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/ggml-metal-fusion.h#L34-L46) |
| **4** | **Dedicated M=1 GEMV kernels (shift-free scaled-`y` `Q4_K`/`Q5_K` at `N_SG=2`, single `x`-load `Q8_0`, 4-row `IQ4_NL`/`IQ3_S`)** | Dense decode (`Gemma-4-12b`, `Qwen3.5-4B`) + MoE `joined_attn` + `moe.tail` LM head | `Q5_K` ~42–47 GB/s (`Gemma-4-12b` ~188 ms layers + 16.3 ms LM head); `Q4_K` `acc[4][8]` spill | **−35 to −48 ms/tok** on `Gemma-4-12b` (`~42 → ~56–58 GB/s`); **−6 to −10 ms/tok** on `Qwen3.5-4B` & `Qwen3-Next` `joined_attn`/`tail` | **Med** | `shaders/15_gemv_batch.metal:260-280,398-515,683-734,1156-1258`, `src/metal/dense_kernels.mm:748`, [`mul_mv.metal:1650-1850,3104`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mv.metal#L1650-L1850) |
| **5** | **`64×32×32` `half`-MMA Prefill GEMM (`6 KiB` smem → 4–5 TGs/core) + `mul_mv_mma` (`M=2..16`)** | All models — Cold Prefill (`M=1024`) and short-prompt TTFT (`M=2..32`) + MTP verify | `1.25–1.44 TFLOP/s` at `M=1024`; **`5.7–8.4 GB/s`** at `M=8..13` (2.2–3.2× TTFT loss) | **1.4–1.5× faster wide prefill** (`~2.0 TFLOP/s`); **2.0–3.0× faster short-prompt TTFT (`M=2..16`)** | **Med** | `shaders/20_gemm.metal:22-35,464-558,933-990`, `docs/benchmarks/gemm-throughput.md:64-70`, [`mul_mm.metal:57-235`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mm.metal#L57-L235), [`mul_mv_mma.metal`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mv_mma.metal) |
| **6** | **MoE `IQ4_XS`/`IQ3_S`/`IQ4_NL` GEMV redesign (threadgroup LUT + `half4` paired dequant + parallel `top_k` down-proj)** | All 4 MoEs (`joined_moe + wave1 = 36.0 ms/tok` on `Qwen3-Next`, `16.0 ms/tok` on `Qwen3.6`) | `21–39 GB/s` (`32–57%` of M1 DRAM) vs `Q8_0` `58–60 GB/s` | **−10 to −14 ms/tok** on `Qwen3-Next` (`34 → ~52–55 GB/s`); **−5 to −7 ms/tok** on `Qwen3.6` & `Gemma-4-26B` | **Med** | `shaders/50_moe_gemm.metal:516-739`, `docs/benchmarks/moe-m1-gemv-opt.md:38-49`, [`mul_mv.metal:3104`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/mul_mv.metal#L3104) |
| **7** | **Transposed coalesced GDN decode kernel (`ls[4]`, 0 TG barriers, fused state writeback)** | Hybrid Qwen models (`Qwen3-Next` 36 GDN, `Qwen3.6` 30 GDN, `Qwen3.5-4B` 24 GDN) | `4.0 ms/tok` kernel + conv/sync bubbles (`Qwen3-Next`); `2.6 ms/tok` (`Qwen3.5-4B`) | **−2 to −5 ms/tok** kernel + **−3 to −4 ms/tok** fused conv/writeback (approaching `2.4 ms/tok` M1 ceiling on 36-layer GDN) | **Low–Med** | `shaders/gated_delta_net.metal:95-227`, [`llama.cpp` `gated_delta_net.metal:43-203`](https://github.com/ggml-org/llama.cpp/blob/5090ef2882aa8c665218b633b840ef48afd186c0/ggml/src/ggml-metal/kernels/gated_delta_net.metal#L43-L203) |
| **8** | **macOS memory residency (`mlock` dense weights + Darwin `VM_PURGABLE_VOLATILE` Expert Cache)** | All 16 GiB RAM-pressure runs (large MoEs & `Gemma-4-12b`) | Occasional XNU compression / swap spikes (`+97.9 MiB` on `Gemma-4-12b`) | Prevents silent `2.0/1.3 GiB/s` compressor collapses (tail latency stability) | **Low** | [`BigMoeOnEdge/docs/cache-sizing.md:180-232`](https://github.com/Helldez/BigMoeOnEdge/blob/2ff9086c3ed04df300ea7ea0f4045193082deaf2/docs/cache-sizing.md#L180-L232), `docs/benchmarks/cross-engine-matrix-2026-12-24.md:17` |

---

## 5. Key Surprises & Open Questions / Fog Notes

1. **Surprise #1 — `bmoe` is NOT a faster Metal GPU MoE engine on Apple Silicon; it is a CPU-core decode engine with Metal prefill.** Attempting to beat `bmoe` on Expert-Streamed MoE solely by micro-optimizing GPU GEMV kernels cannot close the per-layer GPU↔CPU sync (`77.9 waits/tok`) or whole-layer `MTLSharedEvent` I/O barrier (`42.8 ms/tok`). `m1infer` must choose (or A/B test) between: (a) **GPU-autonomous Expert Cache + speculative batching/prefetching** (eliminating per-layer host sync to unlock the GPU's `54 tok/s` resident ceiling) or (b) **a hybrid CPU-decode + Metal-prefill path** for Expert-Streamed MoE when hit rates are `< 0.98`.
2. **Surprise #2 — Split-K FlashAttention was already written in `src/metal/paged_attention.mm:209-269` but never wired into any of the four production runners.** That single missing argument explains ~33% of `Gemma-4-12b`'s and ~35% of `Gemma-4-26B-A4B`'s medium-tier (`n = 1024`) decode time!
3. **Surprise #3 — The `#116` `half`-MMA GEMM regression was a false negative.** `shaders/20_gemm.metal:948,951` forgot to alias `sc[4096]` (`16.4 KiB`) with `smem_h[4864]` (`9.7 KiB`), keeping total threadgroup memory at `26.1 KiB` (1 TG/core on M1's 32 KiB cores) instead of `llama.cpp`'s `6 KiB` (4–5 TGs/core).
4. **Fog Note — Exact CPU vs GPU break-even hit rate on M1 for `m1infer`'s `.m1pack`:** Because `.m1pack` contiguous reads reach `3.0 GB/s` (vs `2.45 GB/s` raw GGUF) and GPU resident throughput is ~2× CPU (`54 vs 27 tok/s`), once split-K attention + concurrent encoders + GPU-side hit-path routing land, GPU decode should beat `bmoe`'s CPU decode cleanly on high-hit MoEs (`≥ 0.94`, like `Qwen3.6` and `Gemma-4-26B`), whereas low-hit MoEs (`0.83–0.89`, `Qwen3-Next-80B`) remain gated by per-expert overlap / cross-layer prefetching or speculative decoding (`#237`) unless `bmoe`-style CPU decode is used for miss layers.
5. **Fog Note — `cross-engine-matrix-2026-12-24.md` pre-`#227` baseline:** As noted in `cross-engine-matrix-2026-12-24.md:7`, the first five models in `#219` ran on the Dec 22 build prior to `#227`. Re-running `#219` after wiring split-K attention (Mechanism #1) will immediately establish the clean post-`#227`/split-K baseline before larger encoder/GEMM rewrites.
