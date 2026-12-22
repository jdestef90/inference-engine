# Performance paths on the M1 Mac Mini: prefill, decode, parity, and the llama-swap replacement

**Date:** 2026-12-20
**Branch:** `feat/qwen4exp`
**Hardware:** base Apple M1 Mac Mini, 16 GiB unified memory, 8-core GPU (Apple7 / Metal 4), ~68.25 GB/s memory bandwidth, macOS 26.6.2 ([ARCH §1](../../ARCHITECTURE.md), [baseline §1](../benchmarks/m1-16gb-baseline.md))
**Question:** what should m1infer try next to reach fast prefill + fast decode + llama.cpp-identical output, grounded in primary sources.

---

## 0. Scope, method, and what is already landed

This is a research note, not a plan. It reads the repo's own design docs and open issues, then follows each performance claim to the source that owns it: the Metal kernels in this repo, llama.cpp's `ggml-metal` at the baseline commit, MLX's Steel GEMM, and Apple's Metal documentation.

Two cautions apply throughout:

- **The issue text is older than the branch.** Several "known bottlenecks" in #35/#42/#43/#44 were already implemented on `feat/qwen4exp`:
  - `64x32x32` vectorized-dequant GEMM with `simdgroup_matrix` (`cb58493`, [shaders/20_gemm.metal](../../shaders/20_gemm.metal)),
  - tiled prefill FlashAttention (`273c965`, [shaders/flash_attention.metal](../../shaders/flash_attention.metal)),
  - chunkwise WY GatedDeltaNet prefill scan (`18117a1`, [shaders/gated_delta_net.metal](../../shaders/gated_delta_net.metal)).
  So the paths below are *past* those tickets, not a restatement of them.
- **Numbers are historical unless stated.** The most detailed decode profile (`qwen4exp-decode-profile.md`) lives on `integration/spec-76`, not on this branch (`git show integration/spec-76:docs/benchmarks/qwen4exp-decode-profile.md`). I quote it as evidence but mark it.

A useful inventory of what is *not* landed: the branch `fix/gemm-half-mma` exists but is empty relative to `feat/m1infer-v1-hardening` (`git diff --stat` shows no changes). Half-precision MMA for the prefill GEMM has been named but never tried.

---

## 1. Executive summary — ranked shortlist

Ranked by expected release-gate progress per unit of risk, not by elegance.

| # | Path | Primary gate | Expected payoff (estimate) | Confidence | Risk | First measurement |
|---|---|---|---|---|---|---|
| **P1** | **Prefill GEMM: half operands + FP32 accum, half threadgroup staging, `BM=128`, pipelined K, function constants** | Dense Cold Prefill ≥ 1.0×; also MoE prefill and Warm TTFT | GEMM 1.1–1.24 → 1.8–2.5 TFLOP/s; dense prefill ~81 → 120–180 tok/s | **High** | Med | `M=2048, N=K=4096` GEMM microbench, all 7 quant formats |
| **P2** | **Decode dispatch floor: measure the empty-kernel cost, then GPU router top-k + GPU-side expert indirection + one CB per token** | Qwen4 7.8 tok/s; Qwen3.6 ≥ 10.5; Gemma-26B ≥ 8.5; dense decode too | Qwen4 2.48 → 4.5–6.0; MoE 6 → 9–10 | Med-High | High | Empty-CB / empty-kernel latency on M1; waits-per-token counter |
| **P3** | **Qwen4 host work on GPU: PLE projection via the existing `ple_*` kernels; fuse the 4 Hyper-Connection stages** | Qwen4 decode | −40 to −100 ms/token (≈ +0.4–0.9 tok/s at the current baseline) | High | Low | `M1INFER_STAGE_PROFILE=1` before/after |
| **P4** | **Decode GEMV layout: split K across simdgroups, `NR=8`, stage x in threadgroup, function constants; fuse the LM head** | Dense decode ≥ 16 / ≥ 9.6 | 36–48 → 52–58 GB/s; Qwen3.5 14.6 → 16.5–18 | Med | Med | Standalone GEMV microbench, then `bench` decode |
| **P5** | **Speculative decode that actually pays: fix `M=2..8` verify cost *and* greedy identity; add n-gram drafting** | Gemma-12b+MTP ≥ 9.6; Qwen3.5 headroom | Gemma-12b 6.4 → 9–11; +20–40% on coding turns via n-gram | Med | Med | 64-token greedy identity, `M=5/M=1` ratio < 1.5× |
| **P6** | **Warm Prefix Turn fixed overhead** | Branched Warm TTFT ≥ 2× (dense) | 0.58×/0.56× → ≥ 2× if per-turn overhead drops under ~200 ms | Med-High | Low-Med | Stage breakdown of a single warm turn |
| **P7** | **Parity localization: per-layer oracle bisect + GGUF metadata scalar audit + chunk-invariance test** | All parity gates (Gemma 0.9904, MoE 0.93/0.985, Qwen4 0.9988) | Unblocks every other gate; may find a one-line metadata bug | **High** | Low | Layer-by-layer cosine curve vs the llama.cpp oracle |
| **P8** | **Bit-exact weight repacking in `.m1pack`** (interleave rows for GEMV/GEMM coalescing) | Decode + prefill bandwidth | 5–15% on bandwidth-bound kernels | Med | Med | A/B microbench on the same weights repacked |
| **P9** | **Gemma-4-26B MoE prefill gap** (57.5 vs llama.cpp 224.4 tok/s) | MoE prefill | Up to 2–3× on that model if the gap is structural | Med | Med | Stage profile of one 512-token chunk |
| **P10** | **llama-swap replacement contract** | Product, not a gate | No perf change; removes the 34–153 s respawn penalty | High | Med | Endpoint/feature matrix vs llama-swap |

**One-sentence recommendation:** do **P7 first** (cheap, can invalidate assumptions), then **P1** and **P2** in parallel, with **P3** folded into P2 because both are the same "per-dispatch cost on Qwen4" problem.

---

## 2. Ground truth: what the M1 GPU can and cannot do

Facts that constrain every path below.

1. **M1 is GPU family Apple7.** The Metal Feature Set Tables list M1-series as `Apple7`, M2 as `Apple8`, M3/M4 as `Apple9`, M5 as `Apple10` ([Metal Feature Set Tables, 2026-11-12](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)). Apple7 supports Metal 3 and Metal 4 APIs, `simdgroup_matrix` fp16/fp32, but **no bf16 MMA** and **no neural accelerators**.

2. **MPP TensorOps on M1 is a portability shim, not an accelerator.** Apple's MPP Programming Guide says the tensor APIs are for "machine learning kernels that leverage GPU neural accelerators in the Apple M5 chip" ([MPP Programming Guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf)). Apple's M5 tech talk is more explicit: "The API is portable. The same code runs across Apple's entire GPU family from M1 to M5. On older GPUs without neural accelerators, TensorOps falls back to optimized shader implementations" ([Apple tech talk 111432](https://developer.apple.com/videos/play/tech-talks/111432)). So building on `mpp::tensor_ops::matmul2d` for M1 means paying the abstraction with no matrix engine behind it. **Rejected as an M1 optimization** (see §4).

3. **The `simdgroup_matrix` fp16 path is the real matrix unit; the fp32 path is not.** MSL exposes `simdgroup_half8x8`, `simdgroup_bfloat8x8` (Metal 3.1+), and `simdgroup_float8x8` ([MSL spec §2.4](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)). A published microbenchmark on Apple silicon measures the same kernel at **3296 GF/s with half operands + float accumulator vs 223 GF/s with float operands** ([Amanita, "Metal GEMM Kernels for LoRA Training"](http://amanitaproject.com/posts/2026-07-29-metal-gemm-kernels-for-lora-training)). The absolute ratio should be treated as workload-specific (the real quantized GEMM gap is 1.37×, §P1), but the direction is corroborated by both reference implementations: llama.cpp's `mul_mm` stages dequantized weights and activations as **half** and uses `simdgroup_float8x8` accumulators ([mul_mm.metal:112-218 @88405c1af](https://github.com/ggml-org/llama.cpp/blob/88405c1af/ggml/src/ggml-metal/kernels/mul_mm.metal)), and MLX's Steel MMA uses `simdgroup_matrix<T,8,8>` with `T = half` and fp32 accumulators ([MLX mma.h:46,181-205](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/steel/gemm/mma.h)). **m1infer is the outlier**: its GEMM dequantizes into `threadgroup float` and uses `simdgroup_float8x8` for both operands ([20_gemm.metal:65-83, 140-183](../../shaders/20_gemm.metal)).

4. **68.25 GB/s is the published peak and ~54–60 GB/s is what a GEMV kernel actually reaches.** The baseline doc uses 68.25 GB/s ([baseline §1](../benchmarks/m1-16gb-baseline.md)); the repo's own GEMV microbenchmark tops out at 54–60 GB/s on a quiet host ([#40 comment](https://github.com/jdestef90/inference-engine/issues/40)). A bandwidth-bound kernel should be judged against the achievable number, not the bus number.

5. **No hardware async copy.** Metal has no `cp.async` equivalent; double buffering is manual threadgroup staging with barriers. `simdgroup_load` can read directly from device memory, which is what m1infer's decode kernels already do.

6. **Threadgroup memory is the scarce resource.** Apple7 exposes at most 32 KiB threadgroup memory per threadgroup (`maxThreadgroupMemoryLength`). m1infer's GEMM currently uses `64*36 + 32*33 = 3360` floats = **13.1 KiB** ([20_gemm.metal:5-11](../../shaders/20_gemm.metal)); llama.cpp's half-staged `64x32` tile uses `64*32*2 + 32*32*2` = **6 KiB** ([mul_mm.metal:55-60 @88405c1af](https://github.com/ggml-org/llama.cpp/blob/88405c1af/ggml/src/ggml-metal/kernels/mul_mm.metal)). Halving the staging doubles the number of resident threadgroups per core.

---

## P1. Prefill GEMM: the one kernel family on every hot path

### Evidence

- m1infer's dense prefill is projection-bound, not attention-bound: throughput is flat from 512 to 4096 prompt tokens, and the GDN scan is ~12–15% of prefill ([#48](https://github.com/jdestef90/inference-engine/issues/48), [#60](https://github.com/jdestef90/inference-engine/issues/60)).
- Measured quantized GEMM: **~1.05–1.24 TFLOP/s at `M=256, N=K=4096`** vs **~1.65 TFLOP/s** for llama.cpp on the same machine ([#41 comment](https://github.com/jdestef90/inference-engine/issues/41), [#60](https://github.com/jdestef90/inference-engine/issues/60)).
- End-to-end: Qwen3.5-4B `pp1024` 81.3 vs baseline 208.8 tok/s; Gemma-4-12b `pp512` 26.7 vs 68.2 ([#35](https://github.com/jdestef90/inference-engine/issues/35)); a later 512-prompt run measured 124 vs 211 and 42 vs 70 ([#76](https://github.com/jdestef90/inference-engine/issues/76)). The ratio is consistently **1.7–2.6×**.
- The current kernel is already `64×32×32` with `simdgroup_matrix` and FP32 accumulation ([20_gemm.metal:1-11](../../shaders/20_gemm.metal)). So "wider tile + simdgroup_matrix" (the original #42 ask) is done; the remaining gap is *how* it stages and multiplies.

### The specific gaps vs llama.cpp/MLX

| | m1infer | llama.cpp `mul_mm` | MLX Steel |
|---|---|---|---|
| Output tile | 64×32 | 64×32 ([mul_mm.metal:53-54](https://github.com/ggml-org/llama.cpp/blob/88405c1af/ggml/src/ggml-metal/kernels/mul_mm.metal)) | `WM×WN` templates ([gemm.h:29-30](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/steel/gemm/gemm.h)) |
| Operand type | **float** | **half** | **half** |
| Accumulator | float | float | float |
| Threadgroup staging | float, 13.1 KiB | half, 6 KiB | half |
| Barriers per K step | 2 threadgroup | 1 threadgroup + simdgroup | 1 threadgroup |
| K step | 32 | 32 | 16/32 |
| Shape specialization | runtime params struct | function constants (`FC_mul_mm_*`) | templates |

Two consequences that are M1-specific:

- **The MMA rate is halved (or worse) by using float operands.** The matrix units are fp16; fp32 fragments are emulated. This is the single largest structural difference.
- **The dequantization is not amortized enough.** Each weight block is dequantized once per 64 output rows (`BM=64`). At `BM=128` the same dequant work feeds twice the MACs. With dequant costing roughly as much as the MMA per K step (order-of-magnitude from the op counts: 8 weights/thread × ~10 int/float ops vs 8 MMAs/thread), widening M is a direct win.

### Expected payoff (derived estimate)

If the GEMM reaches 2.0–2.5 TFLOP/s (1.6–2.0× today), the projection share of dense prefill roughly halves. Given the measured 1.7–2.6× end-to-end deficit and the fact that projections dominate, dense prefill should land at **~1.0–1.3× baseline** for Qwen3.5-4B and Gemma-4-12b. It may not clear the gate alone; it should clear most of it.

### Risk

- Numerical change: half operands round activations and dequantized weights before multiply. That is *less* accurate than today, but it matches the oracle's arithmetic, which is the point of the parity gate (see §5). Tier-1 tests must be re-baselined against a reference that mirrors ggml's rounding, and the parity gate must be re-run.
- Register pressure at `BM=128` with 8 simdgroups: each simdgroup still holds 8 accumulators, so it is the same per-thread budget.
- Threadgroup memory at `BM=128` half staging: `128*32*2 + 32*32*2` = 10 KiB, still under the 32 KiB limit.

### How to verify

1. Standalone GEMM microbench (`M=2048`, `N=K=4096`) for all 7 formats, reporting TFLOP/s and effective weight bandwidth.
2. `M1INFER_STAGE_PROFILE=1` prefill table on Qwen3.5-4B and Gemma-4-12b ([STAGE_DIAGNOSTICS](../benchmarks/STAGE_DIAGNOSTICS.md)).
3. Cold parity + 32-token greedy on both models before and after.
4. Keep the old kernel behind a flag until the new one wins on both throughput and parity.

---

## P2. Decode: the per-dispatch cost is the bottleneck, not the math

### Evidence

The Qwen4 decode profile (on `integration/spec-76`, [profile doc](https://github.com/jdestef90/inference-engine/blob/integration/spec-76/docs/benchmarks/qwen4exp-decode-profile.md)) is the clearest measurement in the repo:

- A decode token issued **~500 `commit_and_wait` calls** before tuning; each single-kernel command buffer cost **~1.5–2 ms of GPU-timestamp time on M1**, even for a tiny kernel.
- Batching each SSM/attention layer into 2 command buffers cut waits to **~82/token** and raised decode from 1.38 to **2.48 tok/s** (1.80×), with bitwise-identical logits.
- After batching, the Hyper-Connection (HC) stages alone are still **~295 ms/token**; per SSM layer the attention half is 5.25 ms and the MoE half 1.94 ms; per attention layer 4.88 + 1.90 ms. Host PLE projection is 42.3 ms/token; LM head 10 ms; expert I/O waits 1.16 ms/SSM layer.
- The remaining hard boundary per layer is the **CPU router top-k**, which must read GPU-produced router logits ([ADR-0004](../../adr/0004-direct-metal-pipeline-and-streaming.md)).

The same pattern appears in the MoE issues: three commit-and-wait stalls per layer, CPU-side router/shared-expert math ([#35](https://github.com/jdestef90/inference-engine/issues/35), [#41](https://github.com/jdestef90/inference-engine/issues/41)). Warm-hit command-buffer collapse was implemented ([#41 comment](https://github.com/jdestef90/inference-engine/issues/41)), but the CPU router read remains.

### The key unresolved question

**Why does a kernel that touches 32 KiB take 0.25–2 ms?** At 68 GB/s, 32 KiB is 0.5 µs. Even at 1% efficiency it should be tens of microseconds. Possible causes, in order of likelihood:

1. Per-encoder or per-command-buffer GPU scheduling latency (the 1.5–2 ms figure was per *single-kernel CB*).
2. Insufficient parallelism: a kernel with one or a few threadgroups leaves 7 of 8 GPU cores idle, so its latency is one threadgroup's serial latency.
3. Barrier/flush costs between dependent dispatches.
4. DVFS ramp after idle (should not apply during continuous decode).

This must be measured before optimizing further: an **empty-kernel microbenchmark** varying (a) kernels per CB, (b) encoders per CB, (c) threadgroup count, with GPU timestamps. If an empty kernel costs 1.5 ms, fusion and CB reduction are the only levers. If it costs 20 µs, then the HC kernels are genuinely slow (too few threads / bad occupancy / serial dependency), and the fix is kernel-level parallelism instead.

### Concrete sub-paths

1. **GPU router top-k.** The repo already has a top-k shader ([shaders/40_topk.metal](../../shaders/40_topk.metal)) and ADR-0004 specifies GPU top-k for sampling. Doing router top-k on GPU removes the per-layer CPU round trip. The expert *indices* then stay on the GPU.
2. **GPU-side expert indirection.** The gather-GEMM already reads from the Expert Cache; if the per-expert row offsets come from a GPU buffer (computed by the router kernel) instead of a host-encoded array, a fully-hit layer needs no host involvement at all.
3. **Deferred miss handling.** Only a cache miss needs host I/O. Encode the layer, commit, and wait only if the *previous* layer's GPU-written miss flag says a miss occurred; otherwise keep encoding into the same CB. This pipelines one layer and gives ~1 wait/token in the warm case.
4. **Fuse HC stages.** Four dispatches per HC site (`hc_mix_attn`, `hc_update_attn`, `hc_mix_ffn`, `hc_update_ffn`) at ~1.6–2.1 ms each is the largest single GPU-time bucket on Qwen4. They are elementwise/normalization work over a few tens of KiB and can be one kernel, or folded into the attention/GEMM prologue/epilogue ([shaders/hyper_connection.metal](../../shaders/hyper_connection.metal)).
5. **One command buffer per token, one compute encoder per token**, with explicit `memoryBarrierWithScope` between dependent dispatches (the dispatch-ordering rule from [#48](https://github.com/jdestef90/inference-engine/issues/48)).

### Expected payoff (derived)

Using the measured per-token components: waits 82 × 1.5 ms ≈ 123 ms; HC ≈ 295 ms (pre-fusion); PLE 42 ms; LM head 10 ms; expert I/O waits ≈ 45 ms. Cutting waits to ~5 and HC to ~50 ms removes roughly 300 ms/token, taking 2.48 → **~4.5–6 tok/s** even before faster kernels. Reaching 7.8 tok/s (128 ms/token) additionally requires the per-layer GPU work to shrink, which is what fusion and better occupancy do.

### Risk

High: this touches expert-miss correctness, command-buffer lifetime, and the router dependency. The mitigation is the existing bitwise logit comparison (the profile's accepted knobs were all bitwise identical) and the Tier-1 qwen4exp/MoE suites.

### How to verify

- Empty-kernel/empty-CB latency table (new microbench).
- `waits_per_token` and `encoders_per_token` counters in the stage profiler.
- Bitwise logits before/after each knob.
- `m1infer bench` decode tok/s and the 7.8/10.5/8.5 gates.

---

## P3. Qwen4 host work: PLE projection on GPU and HC fusion

### Evidence

`Qwen4ExpRunner` still evaluates the PLE sublayer on the host: `ple_sublayer()` calls CPU `matvec(key_w, ...)`, `matvec(value_w, ...)`, `grouped_rms_norm`, and the conv ([src/core/qwen4exp_runner.cpp:1400-1420, 1618-1640](../../src/core/qwen4exp_runner.cpp)). The Metal kernels for exactly these operations already exist ([shaders/60_ple.metal:104-382](../../shaders/60_ple.metal), [src/metal/ple.mm:145-153](../../src/metal/ple.mm)). The profile measures **42.3 ms/token** for `ple_host` ([#89](https://github.com/jdestef90/inference-engine/issues/89), profile doc).

Commits `0974d5c` (parallelize host PLE) and `7d42a72` (PLE on GPU) exist on other branches but are **not ancestors of `feat/qwen4exp`**.

### Expected payoff

Removing 42 ms from a ~400 ms token is ~+0.3 tok/s (2.48 → ~2.8); combined with P2's HC work the two overlap and the combined gain is larger than either alone. Risk is low because the kernels already have parity tests (`test_ple`).

### How to verify

Stage profile (`decode.ple_host` → `decode.ple_gpu`), bitwise/parity on the PLE output, decode tok/s. This is the most "free" win in the list.

---

## P4. Decode GEMV: layout, K-splitting, and the LM head

### Evidence

- Effective decode weight bandwidth is **36–48 GB/s** (`Q4_K` 36.9, `IQ4_XS` 36.7, `Q8_0` 48.4) while the standalone microbench reaches **54–60 GB/s** ([#35](https://github.com/jdestef90/inference-engine/issues/35), [#40](https://github.com/jdestef90/inference-engine/issues/40)). Dense decode: Qwen3.5-4B 14.6 tok/s vs the 16.0 gate ([#40](https://github.com/jdestef90/inference-engine/issues/40)).
- m1infer's GEMV layout: 4 simdgroups × 128 threads; each simdgroup owns **4 different output rows** and walks the full K ([10_gemv.metal:1-6, 127-197](../../shaders/10_gemv.metal)).
- llama.cpp's layout for the same formats: `N_R0` rows **per threadgroup** (`Q8_0` 2, `Q4_K` 2, `IQ4_XS` 2, `IQ3_S` 4, [ggml-metal-impl.h:48-106 @88405c1af](https://github.com/ggml-org/llama.cpp/blob/88405c1af/ggml/src/ggml-metal/ggml-metal-impl.h)), with all simdgroups **splitting K** for the same rows and reducing through threadgroup memory ([mul_mv.metal:513-595](https://github.com/ggml-org/llama.cpp/blob/88405c1af/ggml/src/ggml-metal/kernels/mul_mv.metal)).

Two testable differences:

1. **K-split vs row-split.** With row-split, the 4 simdgroups read 4 streams 4 KiB apart. With K-split, they read 4 adjacent slices of one row: one long sequential stream per row, which is friendlier to DRAM page policy and to the prefetcher. This is a plausible reason the real kernel underperforms its own microbenchmark.
2. **Rows per simdgroup.** `NR=4` amortizes x loads across 4 rows but doubles the per-row weight footprint in flight vs llama.cpp's `N_R0=2`.

Additional ideas:

- **Stage x in threadgroup once per threadgroup.** x is K×2 bytes (5 KiB for K=2560) and is currently re-read by each simdgroup.
- **Function constants for K, N, quant type.** Removes the runtime `if` ladder and enables full unroll; llama.cpp specializes every shape this way ([FC_* constants](https://github.com/ggml-org/llama.cpp/blob/88405c1af/ggml/src/ggml-metal/kernels/common.h)).
- **LM head is a first-class GEMV.** Vocab × hidden is often the largest single matrix per token: for Qwen3.5-4B, 151936 × 2560 Q8_0 ≈ 400 MB → ~8 ms at 48 GB/s, i.e. >10% of a 69 ms token. Fuse the top-k and the final softcap into its epilogue to avoid a second pass.

### Expected payoff

If the real path reaches the microbench's 54–58 GB/s, dense decode rises ~1.15–1.25×: Qwen3.5-4B 14.6 → **16.8–18.2**, clearing the gate. Gemma-4-12b non-draft 4.8 → 5.5–6.0.

### Risk

Medium: 7 quant formats × 2 code paths, each needing parity. Do it format by format behind the existing tests.

### How to verify

Standalone GEMV bandwidth per format with a stable median (see §6), then decode tok/s, then greedy parity.

---

## P5. Speculative decode that actually pays

### Evidence

- External MTP on Gemma-4-12b is **slower** than no draft: 2.61 vs 4.82 tok/s, despite 60% acceptance and 46 ms drafting, because `M=2..5` verification hits a **4.6× latency cliff** (209 ms at `M=1` vs 965–978 ms at `M=2..5`) ([#35](https://github.com/jdestef90/inference-engine/issues/35)).
- The small-batch GEMV exists but its `M=5/M=1` ratio measures **1.7×–5.4×** across runs ([#40](https://github.com/jdestef90/inference-engine/issues/40), [#60](https://github.com/jdestef90/inference-engine/issues/60)). Greedy identity with the verify batch was **17/64** at the last recorded run ([#40 comment](https://github.com/jdestef90/inference-engine/issues/40)).
- llama.cpp does this well: it dispatches a dedicated few-row MMA path for `BS ∈ [2,8]` ([ggml-metal-ops.cpp:2857-2870 @88405c1af](https://github.com/ggml-org/llama.cpp/blob/88405c1af/ggml/src/ggml-metal/ggml-metal-ops.cpp), [mul_mv_mma.metal](https://github.com/ggml-org/llama.cpp/blob/88405c1af/ggml/src/ggml-metal/kernels/mul_mv_mma.metal)).
- The baseline shows n-gram speculation alone is worth **+23% to +48%** on Gemma-4-12b (`--spec-type draft-mtp,ngram-mod`): 7.91–9.55 tok/s vs 6.44 raw ([baseline §4](../benchmarks/m1-16gb-baseline.md)).

### Two distinct bugs, two distinct fixes

1. **Cost:** the batch kernel should read each weight once and do M FMAs. The measured 2.4–4× means it is not achieving that. The likely causes are the branchy `GEMV_BATCH_ACC_8` ladder (8 runtime `if`s per weight) and re-loading x per m ([15_gemv_batch.metal:9-21](../../shaders/15_gemv_batch.metal)). Template/function-constant on M, load x once into registers, and the ratio should approach 1.1–1.3×.
2. **Identity:** greedy identity must be exact. If the verify batch uses a different accumulation order than `M=1`, logits differ and the argmax can flip. Either match the reduction order exactly or prove that the accepted-token identity holds over a large corpus. This is a correctness gate, not a perf knob.

**n-gram drafting** is independent and cheap: a suffix automaton over the prompt/context proposes a continuation, the model verifies it in one batch. For coding agents (large repeated file context) this is often the best speculator, and it needs no draft model or extra memory. The Qwen4 `nextn` MTP head is deliberately not executed ([ARCH §6](../../ARCHITECTURE.md)), which is fine if n-gram covers the same ground more cheaply.

### Expected payoff

Gemma-4-12b+MTP from 6.4 to **9–11 tok/s**; Qwen3.5-4B +20–40% on coding turns.

### Risk

Medium. Identity is the hard part; measure over ≥ 512 greedy tokens, not 64.

### How to verify

`M=5/M=1` latency ratio < 1.5× on a quiet host; 100% greedy identity over 512 tokens; then the decode gate.

---

## P6. Warm Prefix Turn TTFT

### Evidence

Branched Warm TTFT is **0.58× (Qwen3.5-4B) and 0.56× (Gemma-4-12b)** of baseline where the gate needs **≥ 2×**. Only Qwen3.6-35B-A3B passes at 23× ([#48](https://github.com/jdestef90/inference-engine/issues/48), [#58](https://github.com/jdestef90/inference-engine/issues/58)). Baseline warm TTFT at 5.9K is 0.67 s (Qwen3.5) and 2.35 s (Gemma-12b) ([baseline §5](../benchmarks/m1-16gb-baseline.md)).

A warm turn evaluates only a ~45-token suffix. If m1infer takes ~1.2 s where the baseline takes 0.67 s, the suffix prefill cannot be the cost; it is fixed per-turn overhead.

### What to measure

Break a warm turn into: radix lookup, KV page-table setup, SSM/Prefix Checkpoint restore, suffix prefill, LM head + sampling, and command-buffer setup. The suspects are (a) restoring or re-materializing pages, (b) re-evaluating from the last checkpoint instead of the tip (noted as a known gap in [#76](https://github.com/jdestef90/inference-engine/issues/76)), and (c) per-turn pipeline/encoder creation.

### Expected payoff

If overhead drops below ~200 ms, Qwen3.5 warm TTFT ≈ 0.2 s vs 0.67 s baseline = 3.3× → gate passes. This is high value per unit of work and mostly plumbing.

### Risk

Low to medium; the state-restore path is correctness-sensitive (`test_server` covers it).

---

## P7. Parity localization: find the stage, don't tune tolerances

### Evidence

- Gemma-4-12b cold parity: **0.9904 (Q8_0) / 0.9677 (F16)**, 3/32 greedy ([#60](https://github.com/jdestef90/inference-engine/issues/60)). The RoPE `rope_freqs` bug was real and fixed (0.9617 → 0.9904).
- Qwen3.6-35B-A3B: **0.930 / 0.929**; Gemma-4-26B-A4B: **0.985 / 0.983**, both with 32/32 greedy agreement ([#48](https://github.com/jdestef90/inference-engine/issues/48)).
- Qwen4-35B-A3B: **0.9988 cold / 0.9987 warm** ([#88](https://github.com/jdestef90/inference-engine/issues/88)).
- Per-layer hidden cosine for Gemma-12b: ≥0.99998 through L23, then 0.99964 (L28), 0.99811 (L32 worst), 0.99927 (L47); increment error 4–11% from L25, evenly split between SWA and global layers ([#60](https://github.com/jdestef90/inference-engine/issues/60)).
- **Chunk-size sensitivity:** `--chunk-size 1` vs `2048` differ at cosine **0.9846** on Gemma-12b ([#60](https://github.com/jdestef90/inference-engine/issues/60)). This is a red flag: the chunked prefill path is not numerically equivalent to token-by-token execution, independent of the oracle. Localize this first.

### High-value hypotheses, cheapest first

1. **GGUF metadata scalars.** Attention scale is the classic one: llama.cpp carries an explicit `f_attention_scale` hyperparameter (logged per model at [llama-model.cpp:2735,2863 @88405c1af](https://github.com/ggml-org/llama.cpp/blob/88405c1af/src/llama-model.cpp)) and passes a derived `kq_scale` into every attention op ([llama-graph.cpp:3254-3342 @88405c1af](https://github.com/ggml-org/llama.cpp/blob/88405c1af/src/llama-graph.cpp)); for some families it is not simply `1/sqrt(head_dim)`. If m1infer hardcodes `1/sqrt(d_head)`, global Gemma layers with `d=512` would be systematically wrong while everything else looks fine. Audit: attention scale, RMSNorm eps (per norm), rope theta and `rope_freqs`, logit softcap, embedding scale, post-FFN norm placement, GeGLU vs SwiGLU, expert top-k normalization, and `final_logit_softcapping`.
2. **Chunk invariance.** Compare m1 chunk=1, m1 chunk=2048, and the oracle on the same prompt. Whichever m1 variant is farther from the oracle contains the bug. Also check whether the GDN/Prefix Checkpoint path is exactly state-carrying across chunk boundaries.
3. **Per-layer oracle bisect.** llama.cpp exposes layer-input embeddings (`llama_set_embeddings_layer_inp`/`llama_get_embeddings_layer_inp`, [#60](https://github.com/jdestef90/inference-engine/issues/60)); align them with m1's `hidden` dumps ([STAGE_DIAGNOSTICS](../benchmarks/STAGE_DIAGNOSTICS.md)). Find the first layer where the increment (not the accumulated cosine) jumps.
4. **Within-layer swap test.** Dump the layer input, implement a scalar CPU reference of that layer that mirrors ggml exactly, and compare m1's stage outputs against it one sub-stage at a time (attn norm → QKV → RoPE → attention → residual → FFN norm → gate/up → activation → down → residual).
5. **KV quant round-trip.** Q8_0 quantize/dequantize must match ggml bit-for-bit (`d = amax/127`, `roundf(x/d)`). If it does not, every layer's K/V is slightly different. F16 KV is a diagnostic, not a fix: the Gemma failure is similar in both, which already deprioritizes it ([#60](https://github.com/jdestef90/inference-engine/issues/60)).
6. **Oracle fairness for MoE.** `bench_suite.py` runs MoE oracles with `--n-cpu-moe 999` ([BENCH_SUITE](../benchmarks/BENCH_SUITE.md)), i.e. experts on CPU. That is a different arithmetic path from m1's GPU gather-GEMM; part of the 0.93/0.985 gap may be oracle path, not m1 error. Cross-check with m1's own CPU tracer (exists for qwen4exp) and with llama.cpp on a MoE small enough to keep experts on GPU.

### Expected payoff

High optionality: a metadata scalar or a chunk-state bug could move 0.99 → 0.999 in one change. Even if not, the per-layer curve turns "parity" from a vague gate into a named stage.

### Risk

Low. This is diagnostic work; it changes nothing until a cause is proven.

---

## P8. Bit-exact weight repacking in `.m1pack`

`.m1pack` is m1infer's own format and promises lossless packing with zero re-quantization ([ARCH §5](../../ARCHITECTURE.md)). That permits **layout** changes that GGUF users cannot make:

- Interleave the 4 rows a GEMV simdgroup reads, so one thread's 4 row-blocks are contiguous instead of 4 KiB apart.
- Store K-blocks in the order the GEMM's K loop consumes them, so the dequant reads are sequential.
- Keep expert `gate/up/down` side by side (already done).

This is a bandwidth play for both decode and prefill, and it composes with P1/P4. Risk: the pack reader/writer and every kernel's indexing must agree; `test_weight_pack` plus parity cover it. Do it *after* P1/P4 settle the access patterns, or you will repack twice.

---

## P9. The unexplained Gemma-4-26B MoE prefill gap

The cross-engine table in [#76](https://github.com/jdestef90/inference-engine/issues/76) has an anomaly:

| Model | m1infer pp | llama.cpp pp | Reading |
|---|---:|---:|---|
| Qwen3.6-35B-A3B | 77.6 | 60.4 | m1infer **leads** |
| Gemma-4-26B-A4B | 57.5 | 224.4 | llama.cpp **3.9× ahead** |
| Gemma-4-12B | 42.3 | 70.3 | 1.7× |
| Qwen3.5-4B | 124.1 | 210.8 | 1.7× |

Two streamed MoEs, opposite outcomes. That points at something model-specific in the Gemma MoE prefill path (expert batching, staging ring, GeGLU path, or a per-layer sync), not at a generic GEMM limit. Worth a stage profile before assuming P1 fixes it.

---

## P10. Fully replacing llama-swap

llama-swap is not just a model switcher; it is a multi-backend proxy with a large surface ([llama-swap README](https://github.com/mostlygeek/llama-swap)): arbitrary per-model `cmd` backends, `aliases`, `ttl`, `macros`, `groups`/peers, profiles, `/running`, pause/resume, `/metrics`, a web UI, log streaming, and OpenAI/Anthropic/audio/image/rerank endpoints.

`m1infer serve` today ([ARCH §9](../../ARCHITECTURE.md)) covers: chat/completions, completions, models, health, status, unload, `models.json` + aliases, API key, SSE, queue, abort, idle eviction, prefix persistence across restart.

The gap for the user's daily workflow:

| llama-swap capability | m1infer | Consequence |
|---|---|---|
| `/v1/responses`, `/v1/embeddings`, `/v1/messages` | no | Some clients will fail |
| Front arbitrary backends (multimodal engine, whisper, image) | no (`POST /unload` coexistence only) | The multimodal model has no route |
| `/running`, pause/resume, profiles | no | Operational parity missing |
| Web UI, `/metrics`, log streaming | no | Convenience only |
| Per-model `cmd`/`cmdStop` | n/a | Different product model |

**Recommendation:** full replacement is a product decision with three shapes. (a) m1infer becomes the only backend and non-text models are dropped. (b) m1infer adds a passthrough/peer route so it can front external engines. (c) Keep llama-swap as the front door and register m1infer as a backend for the 5 text models, with no TTL on m1infer so it stays loaded. (c) is available today and removes the 34–153 s respawn penalty for the text models ([baseline §6](../benchmarks/m1-16gb-baseline.md)); (b) is the only path to a true single-binary replacement. Do not build (b) before the perf gates are green.

---

## 3. Rejected or low-value ideas (and why)

| Idea | Verdict | Evidence |
|---|---|---|
| MPP `matmul2d` / Metal 4 TensorOps as an M1 speedup | **Reject** | No neural accelerators on Apple7; TensorOps falls back to shader implementations ([MPP guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf), [tech talk 111432](https://developer.apple.com/videos/play/tech-talks/111432), [feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)) |
| ANE / CoreML prefill for v1 | **Reject for v1** | 16-core ANE is reachable only through CoreML; FP16-only weights would need a second copy of the model on a 16 GiB host; arbitrary ops (RoPE, GDN recurrence, paged KV) do not map cleanly. The `Prefill Runner` seam exists for v2 ([ARCH §12](../../ARCHITECTURE.md)) |
| F16 KV as a performance fix | **Reject** | No decode gain, 2× KV memory ([#89](https://github.com/jdestef90/inference-engine/issues/89) profile) |
| F32 residual stream for Gemma parity | **Reject** | Measured worse: 0.9904 → 0.9706 ([#60](https://github.com/jdestef90/inference-engine/issues/60)) |
| More GatedDeltaNet scan optimization | **Deprioritize** | GDN is ~12–15% of prefill after chunking ([#48](https://github.com/jdestef90/inference-engine/issues/48)); chunkwise is landed |
| Larger prefill chunks (4096/8192) | **Reject** | Throughput is flat 512→4096 ([#48](https://github.com/jdestef90/inference-engine/issues/48)); scratch and Expert Cache pressure grow |
| Persistent decode kernel across layers | **Reject** | Metal has no grid-wide sync; a single threadgroup cannot fill 8 cores |
| bf16 MMA on M1 | **Reject** | `simdgroup_bfloat8x8` needs Apple9+; m1infer emulates bf16 today |
| Expert Cache policy changes | **Deprioritize** | Measured 0.94 (Qwen3.6) / 0.96 (Gemma-26B) after the horizon fix; "every variant replayed identically at real capacity" ([#55](https://github.com/jdestef90/inference-engine/issues/55)) |
| More `commit_and_wait` batching without measuring the floor | **Stop** | Batch count was cut 500 → 82, yet 82 waits × 1.5 ms ≈ 123 ms remains; the next step is knowing *why* a wait costs 1.5 ms |

---

## 4. Accuracy localization strategy (consolidated)

The gates are defined against llama.cpp, so the objective is **agreement with the oracle**, not maximum precision. That reframing matters: m1infer's GEMM is currently *more* precise than llama.cpp's (float operands vs half). "Improving" precision can move parity away from the oracle, as the F32-residual experiment showed.

A systematic method, in order:

1. **Static audit (hours).** Every GGUF scalar that enters the math: attention scale, all eps values, rope theta/`rope_freqs`/scaling, softcap(s), embedding scale, norm placement (sandwich norms), activation, expert top-k normalization, KV quant type. Compare against llama.cpp's `llm_load_hparams`/graph construction for the same file. A one-line error here explains more than a kernel rewrite.
2. **Invariance tests (hours).** For one prompt, compare: m1 chunk=1, m1 chunk=2048, oracle. Also Q8_0 vs F16 KV. Anything that changes m1's output by more than 1e-5 is a candidate bug, independent of the oracle.
3. **Per-layer oracle bisect (days).** Layer-input embeddings from llama.cpp vs m1 hidden dumps, per position. Plot incremental error per layer. Find the first jump.
4. **Within-layer stage bisect (days).** Scalar CPU reference of one layer that mirrors ggml exactly; swap sub-stages one at a time. Dump `ffn_out` and `router` too ([STAGE_DIAGNOSTICS](../benchmarks/STAGE_DIAGNOSTICS.md)).
5. **Kernel bit-exactness (days).** Each kernel vs a scalar reference that implements *llama.cpp's* arithmetic: dequant to half, half×half MMA, fp32 accumulate in ggml's K order. If a kernel cannot be made bit-exact, bound it and check the bound against the gate.
6. **Oracle sanitation.** For MoE, separate oracle-path error from m1 error (CPU-MoE oracle vs m1 CPU tracer vs llama.cpp-GPU on a smaller MoE).
7. **Precision policy once localized.** Default: mirror ggml on the hot path (half operands, fp32 accum, same block order), keep fp32 for norms/softmax/rope/SSM state. Any deviation must be justified by a stage measurement, per the #60 rule.

---

## 5. Measurement hygiene

Every number in this repo moves 20–50% with host state. The documented examples: GEMV 55 → 45 GB/s when another inference server runs ([#48](https://github.com/jdestef90/inference-engine/issues/48)); `M=5/M=1` from 1.7× to 5.4× across runs ([#40](https://github.com/jdestef90/inference-engine/issues/40)); Q8_0 31–43 → 54–60 GB/s ([#40 comment](https://github.com/jdestef90/inference-engine/issues/40)).

Rules that make a gate trustworthy:

1. **Quiet host, checked not assumed.** `uptime` load, `vm.swapusage`, `pmset -g therm`, and no `bmoe-server`/`llama-server` running. Stop them; do not benchmark around them. [#92](https://github.com/jdestef90/inference-engine/issues/92) already specifies a `--quiet-check`.
2. **Median of N=3 (min/median/max + CV reported), warm-up run discarded.** Never assert on a best-of-N.
3. **Interleave A/B** within one process when comparing kernels, so thermal drift hits both.
4. **Long enough timed regions.** A kernel that runs 2 ms is mostly launch noise; loop it to ≥100 ms, many windows.
5. **GPU timestamps for GPU claims, wall time for host claims.** The stage profiler already does this ([STAGE_DIAGNOSTICS](../benchmarks/STAGE_DIAGNOSTICS.md)).
6. **Same inputs, same binary, same KV quant, same prompt seed** across engines; the oracle must be the same llama.cpp commit and flags as the baseline.
7. **Power/thermal state recorded** (`powermetrics --samplers gpu_power` or `pmset -g therm`), charger connected, no display sleep.
8. **Memory by `footprint`/`vm_stat`, not RSS.**
9. **A contended run is marked invalid, not reported.** The 0.9988 vs 0.999 Qwen4 cosine and the 36.8 GB/s GEMV outlier are examples of numbers that should be quarantined rather than argued about.
10. **SKIP is a failure** ([BENCH_SUITE](../benchmarks/BENCH_SUITE.md)), and reduced-token smoke runs must be labeled as such.

---

## 6. Suggested next 3 tickets

### Ticket 1 — "GEMM: half-operand MMA, `BM=128`, pipelined K, function constants"
- **Scope:** [shaders/20_gemm.metal](../../shaders/20_gemm.metal), [src/metal/dense_kernels.mm](../../src/metal/dense_kernels.mm), MoE gather-GEMM's dense portion.
- **Change:** stage A and dequantized W as `half`; use `simdgroup_half8x8` operands with `simdgroup_float8x8` accumulators; widen the M tile to 128 with 8 simdgroups; double-buffer the K stage (dequant K+1 while MMA K); specialize K/N/quant via function constants.
- **Acceptance:** all 7 formats pass Tier-1 parity against a ggml-mirroring reference; `M=2048,N=K=4096` TFLOP/s ≥ 1.8; Qwen3.5-4B and Gemma-4-12b prefill improve and their parity does not regress.
- **Why first:** one kernel family, the largest documented compute gap, and the change is also the parity-alignment change.

### Ticket 2 — "Measure and remove the per-dispatch floor: GPU router top-k, deferred-miss single-CB decode"
- **Scope:** Qwen4/MoE runners, [src/metal/moe_kernels.mm](../../src/metal/moe_kernels.mm), [shaders/40_topk.metal](../../shaders/40_topk.metal).
- **Change:** add an empty-kernel latency microbench (kernels/CB × threadgroups × encoders); move router top-k to GPU; compute expert row offsets on GPU; wait only when the previous layer reported a miss; fuse the four HC stages.
- **Acceptance:** empty-kernel table recorded; waits/token ≤ 8 warm; Qwen4 decode ≥ 4.5 tok/s with bitwise-identical logits; Qwen3.6-35B-A3B and Gemma-4-26B-A4B decode improve with parity intact.
- **Why second:** it is the largest absolute decode cost and the same fix serves three model families.

### Ticket 3 — "Parity localization: metadata audit, chunk-invariance, per-layer oracle bisect"
- **Scope:** diagnostic only; `scripts/`, `M1INFER_STAGE_DUMP`, a comparison script.
- **Change:** audit every math scalar from GGUF against llama.cpp; run m1 chunk=1 vs chunk=2048 vs oracle on Gemma-4-12b, Qwen3.6-35B-A3B, Gemma-4-26B-A4B, Qwen4; produce per-layer incremental-error curves; report the first diverging stage per model.
- **Acceptance:** a written finding per model naming the first diverging stage (or proving the oracle path is the difference for MoE), with the dump/commands archived.
- **Why third (but start it now):** it is cheap, it can invalidate the assumptions behind Tickets 1–2, and it converts every remaining parity gate into a named bug.

---

## References

**Repo docs**
- [docs/ARCHITECTURE.md](../../ARCHITECTURE.md) (§1 hardware, §5 models, §6 pipeline, §7 prefix cache, §10 gates)
- [docs/benchmarks/m1-16gb-baseline.md](../benchmarks/m1-16gb-baseline.md), [BENCH_SUITE.md](../benchmarks/BENCH_SUITE.md), [STAGE_DIAGNOSTICS.md](../benchmarks/STAGE_DIAGNOSTICS.md)
- [docs/adr/0004-direct-metal-pipeline-and-streaming.md](../../adr/0004-direct-metal-pipeline-and-streaming.md)
- [GLOSSARY.md](../../../GLOSSARY.md)

**Repo code**
- [shaders/20_gemm.metal](../../shaders/20_gemm.metal), [shaders/10_gemv.metal](../../shaders/10_gemv.metal), [shaders/15_gemv_batch.metal](../../shaders/15_gemv_batch.metal), [shaders/flash_attention.metal](../../shaders/flash_attention.metal), [shaders/gated_delta_net.metal](../../shaders/gated_delta_net.metal), [shaders/60_ple.metal](../../shaders/60_ple.metal), [shaders/hyper_connection.metal](../../shaders/hyper_connection.metal)
- [src/core/qwen4exp_runner.cpp](../../../src/core/qwen4exp_runner.cpp), [src/metal/ple.mm](../../../src/metal/ple.mm)

**Issues** (jdestef90/inference-engine)
- #35, #40, #41, #42, #43, #44, #46, #48, #51, #52, #53, #54, #55, #56, #57, #58, #59, #60, #76, #88, #89, #91, #92

**llama.cpp (commit `88405c1af`, 2026-12-10)**
- `ggml/src/ggml-metal/kernels/mul_mm.metal`, `mul_mv.metal`, `mul_mv_mma.metal`, `dequantize.h`, `common.h`
- `ggml/src/ggml-metal/ggml-metal-ops.cpp`, `ggml-metal-device.cpp`, `ggml-metal-impl.h`

**MLX**
- `mlx/backend/metal/kernels/steel/gemm/mma.h`, `gemm.h`, `kernels/steel_gemm_fused.h`

**Apple**
- [Metal Shading Language Specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf) (§2.4 matrix types, §6.8.2 matrix ops, §7 MPP)
- [Metal Feature Set Tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)
- [Metal Performance Primitives Programming Guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf)
- [Tech talk: Accelerate your ML workloads with the M5 and A19 GPUs](https://developer.apple.com/videos/play/tech-talks/111432)
- Local SDK headers: `Metal.framework/Headers/MTLTensor.h`, `MTLDevice.h`; `MetalPerformancePrimitives.framework/Headers/MPPTensorOpsMatMul2d.h`

**Other**
- [Amanita, Metal GEMM kernels for LoRA training](http://amanitaproject.com/posts/2026-07-29-metal-gemm-kernels-for-lora-training) (half vs float operand microbenchmark)
- [llama-swap README](https://github.com/mostlygeek/llama-swap)
