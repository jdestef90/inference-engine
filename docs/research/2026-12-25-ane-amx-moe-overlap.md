# ANE Heterogeneous Prefill & CPU/AMX Overlap Assessment for MoE and Sub-agent Models (#257)

**Parent Spec / Map:** [#253](https://github.com/jdestef90/inference-engine/issues/253) · **Ticket:** [#257](https://github.com/jdestef90/inference-engine/issues/257) · **Date:** 2026-12-25  
**Target Hardware:** Base Apple M1 (8-core GPU `MTLGPUFamily.apple7` @ 2.617 TFLOP/s, 16-core ANE @ ~5.5 TFLOP/s FP16, 4P+4E CPU with 1 shared P-cluster AMX @ ~1.64 TFLOP/s FP32), 16 GiB LPDDR4X-4266 Unified Memory (`68.25 GB/s` bus, `13.5 GiB` **Memory Ledger** ceiling), APFS NVMe (`3.35–3.70 GB/s` peak sequential `dd`, `2.3–3.0 GB/s` sustained multi-lane), macOS 26.6.2 (Build `25G83`).

---

## Executive Verdict

| Target | Verdict | Max `M=1024` Cold Prefill Speedup (ANE+Metal Conc., NVMe-bounded) | 1-Bucket ANE Bundle (`linear_u8`) RAM & SSD | Primary Blocker |
|---|---|---:|---:|---|
| **`Gemma-4-26B-A4B`** (30L MoE) | **NO-GO** | **1.22×** seq / **1.27×** conc. | `1.53 GiB` (`1.65 GB`) | Steals **19.2%** of **Expert Cache** (`7.96 → 6.43 GiB`) on a decode-priority model below its `8.5 tok/s` floor; dense `Q8_0` projections are only `27.6%` of wall time |
| **`Qwen3.6-35B-A3B`** (40L trunk MoE) | **NO-GO** | **1.21×** seq / **1.23×** conc. *(hits NVMe wall)* | `1.31 GiB` (`1.41 GB`) | Dense projections are `26.3%` of wall time; `17.11 GB` Mode-A expert read sets a `5.1–6.8 s` NVMe floor; steals **13.4%** of capped **Expert Cache** (`8.88 → 7.69 GiB`) |
| **`Qwen4-35B-A3B`** (40L trunk MoE) | **NO-GO** | **1.06×** seq / **1.06×** conc. | `1.31 GiB` (`1.41 GB`) | Dense projections are only `8.7%` of `23.7 s` prefill; real bottleneck is **92,160 per-token Metal HC dispatches** (`qwen4exp_ssm.cpp:192–246`) + PLE + NVMe floor (`5.5–7.3 s`) |
| **`Qwen3-Next-80B-A3B`** (48L MoE) | **NO-GO** | **1.04–1.09×** *(NVMe-dominated)* | `1.58 GiB` (`1.69 GB`) | `41.07 GB` Mode-A expert read (`12.3–16.4 s` NVMe floor); ANE shrinks attention/GDN (`2.37 s`) only to expose hidden partial-prefetch I/O; cuts **Expert Cache** by **18.5%** (`8.50 → 6.93 GiB`) |
| **`Gemma-4-12b`** (48L dense) | **NO-GO** *(full)* | **2.26×** theoretical *(only **1.19×** partial)* | `10.15 GiB` (`10.90 GB`) | **Exceeds 16 GB RAM**: `8.00 GiB` Metal `Q5_K_XL` + `10.15 GiB` `linear_u8` = `18.15 GiB` >> `13.5 GiB` ledger (even failed-parity 4-bit = `13.08 GiB` leaves `0.42 GiB`). Partial `14/48` layers yields only `1.19×` |
| **Dense ≤ 6–7B sub-agent** (e.g., `Qwen3.5-4B`) | **GO** *(keep & extend)* | **1.66×** measured (24/32L) → **~2.08×** (32/32L) | `2.53 GiB` (24L) / `3.32 GiB` (32L) | Already fits cleanly inside `13.5 GiB` ledger (`~6.0 GiB` total Metal+ANE for 32L, `0.00 MiB` swap). Only viable ANE target on 16 GB M1 |
| **CPU AMX (`Accelerate` / `BNNS`) overlap** | **NO-GO** | **≤ 1.00×** decode / **≤ 1.08×** prefill | `0.57–2.14 GiB` FP32 dup *(if cached)* | `M=1` decode is UMA bandwidth-bound (`54–61 / 68.25 GB/s` already saturated by Metal); `cblas_sgemv` is FP32-only (**4.1×–69× slower** than Metal in `#240`); CPU↔GPU sync breaks joined CBs (`+30–60 ms/tok`) |

**Bottom line:** Do **not** port the **ANE Prefill Bundle** (`ADR-0010`) to any of the four **Expert-Streamed** MoE models or to `Gemma-4-12b`, and do **not** invest in CPU/AMX (`Accelerate` / `BNNS`) compute overlap. Keep ANE strictly scoped to **RAM-Resident** dense sub-agent models `≤ 6–7B` parameters (starting with completing `Qwen3.5-4B`'s 8 uncompiled full-attention layers and adding an offline E5RT specialization warm-up inside `m1infer pack --ane`).

---

## 1. Exact Per-Model Weight, FLOP, and Prefill Wall-Time Decomposition (`M = 1024`)

### 1.1 Exact GGUF Architecture & Parameter Inventory

All parameter counts, tensor shapes, quant types, and byte sizes below were parsed directly from the local GGUF headers in `/Users/justin/models/gguf/` (`Qwen3.5-4B-UD-Q4_K_XL.gguf`, `gemma-4-12b-it-UD-Q5_K_XL.gguf`, `gemma-4-26B-A4B-it-UD-IQ4_NL.gguf`, `Qwen_Qwen3.6-35B-A3B-IQ4_XS.gguf`, `Qwen4-35B-A3B-UD-IQ4_NL-0000{1,2}-of-00002.gguf`, `Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf`). For `Qwen3.6-35B-A3B` and `Qwen4-35B-A3B`, `block_count = 41` includes `blk.40` (the **nextn MTP Head**, `nextn_predict_layers = 1`), so trunk prefill executes **40 layers** (`30 GDN + 10 full attention`), confirmed in `src/core/qwen4exp_metal_runner.cpp:197,705` and `docs/benchmarks/qwen4exp-nextn-budget-gate.md:6`.

| Model | Trunk Layers (`GDN / Full / SWA`) | `d_model` | MoE (`E / top_k`, `expert_ff`) | Shared / Dense `d_ff` | Dense Attn/GDN Params (M) | Dense FFN / Shared Exp Params (M) | Aux Dense Params (M) *(router, HC, PLE, idx)* | Active Routed MoE Params/tok (M) | Total Trunk Expert Bytes (GiB / GB) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`** *(cal. ref)* | `32` (`24 / 8 / 0`) | `2560` | Dense | `9216` | `1,304.2` | `2,264.9` | `0.0` | `0.0` | `0.00` |
| **`Gemma-4-12b`** *(dense)* | `48` (`0 / 8 / 40`) | `3840` | Dense | `15360` | `2,406.5` | `8,493.5` | `0.0` | `0.0` | `0.00` |
| **`Gemma-4-26B-A4B`** | `30` (`0 / 5 / 25`) | `2816` | `128 / 8`, `704` | `2112` *(parallel)* | `1,110.2` | `535.3` | `10.8` *(router)* | `1,427.4` | `10.26 / 11.02` |
| **`Qwen3.6-35B-A3B`** | `40` (`30 / 10 / 0`) | `2048` | `256 / 8`, `512` | `512` *(shared)* | `1,283.2` | `125.8` | `21.0` *(router)* | `1,006.6` | `15.94 / 17.11` |
| **`Qwen4-35B-A3B`** | `40` (`30 / 10 / 0`) | `2048` | `256 / 8`, `512` | `512` *(shared)* | `1,283.2` | `125.8` | `393.2` *(HC `346.6`, rtr `21.5`, PLE `21.0`, idx `14.4`)* | `1,006.6` | `17.00 / 18.25` |
| **`Qwen3-Next-80B-A3B`** | `48` (`36 / 12 / 0`) | `2048` | `512 / 10`, `512` | `512` *(shared)* | `1,539.8` | `151.0` | `50.3` *(router)* | `1,509.9` | `38.25 / 41.07` |

*Architectural notes from GGUF & runners:*
- In `Gemma-4-12b` and `Gemma-4-26B-A4B`, global attention layers (`8/48` and `5/30`, `d_head=512`) tie `K=V` (no separate `attn_v.weight`); SWA layers (`d_head=256`, `window=1024`) have separate `attn_v.weight`.
- In `Gemma-4-26B-A4B`, every dense projection (`attn_q/k/v/o` and the parallel `ffn_gate/up/down` branch, `src/core/gemma4moe_runner.cpp:341–362`) is stored in **`Q8_0`** — our fastest Metal GEMM format (`1.44 TFLOP/s` in `docs/benchmarks/gemm-throughput.md:56`).
- In all four MoEs, the shared expert (`src/core/qwen35moe_runner.cpp:422–436`, `src/core/qwen4exp_metal_runner.cpp:1260–1270`) or parallel dense FFN (`src/core/gemma4moe_runner.cpp:343–362`) reads the **same post-attention residual** as the routed MoE experts, making it mathematically independent of routed MoE GEMM within the same layer.

### 1.2 FLOPs Share vs. Measured Wall-Time Share at `M = 1024` Cold Prefill

FLOP share overstates ANE opportunity on MoE models because non-GEMM stages (GDN recurrence, paged attention, Hyper-Connection dispatches, PLE table I/O, and Mode-A NVMe expert streaming) dominate wall time. To avoid textbook estimates, we anchor every stage to measured `m1infer` Apple M1 kernel rates:
- **Metal dense GEMM (`encode_gemm`):** `1.25–1.44 TFLOP/s` (`Q8_0 = 1.44`, `IQ4_NL = 1.38`, `IQ4_XS = 1.33`, `Q4_K = 1.28`, `Q5_K = 1.25`; `docs/benchmarks/gemm-throughput.md:50–56`).
- **Metal routed MoE gather-GEMM (`moe_gate_up_gemm` + `moe_down_gemm`):** `0.98 TFLOP/s` (`docs/benchmarks/moe-gemm-isolation.md:76–79`).
- **Metal GDN chunkwise prefill (`#231`):** `27.4 ms/layer` (`Qwen3.5/3.6`), `30.8 ms/layer` (`Qwen4`), `29.0 ms/layer` (`Qwen3-Next`) at `M=1024` (`docs/benchmarks/gdn-prefill-opt.md:44–49`).
- **Live end-to-end ANE effective throughput (calibrated from `#246`):** On `Qwen3.5-4B` (`M=1024`), compiling 24/32 GDN layers (`5,554 GFLOP`) reduced Cold Prefill from `7,407.72 ms → 4,466.89 ms` (**`1.658×`**, saving `2,940.8 ms` = `122.5 ms/layer`; issue `#246`). Subtracting `122.5 ms/layer` from Metal's `178.0 ms/layer` (`231.4 GFLOP / 1.30 TFLOP/s`) yields **`55.5 ms/layer` = `4.17 TFLOP/s` live effective ANE throughput** (including `linear_u8_per_channel` dequantization, `AneSharedSurface` handoff, and CoreML dispatch — tightly aligned with `#214`'s `4.1–5.05 TFLOP/s` isolated spike).

| Model (`M=1024` Cold Prefill) | Measured Wall Time (`tok/s`) | Dense Attn/GDN FLOPs (Share) → Metal Time | Shared / Dense FFN FLOPs (Share) → Metal Time | Routed MoE FLOPs (Share) → Metal Time | Non-GEMM GPU + Host + I/O Remainder | Mode-A NVMe Expert Floor (`@3.35–2.5 GB/s`) | **Dense Wall-Time Share** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`** *(cal. ref)* | `7.41 s` (`138.2`)* | `2,671 GF` (`35.6%`) → `2.05 s` | `4,639 GF` (`61.8%`) → `3.57 s` | `0 GF` (`0%`) → `0.00 s` | `1.79 s` (`24.1%`, GDN `~0.89 s` + attn) | `0.00 s` | **`75.9%`** |
| **`Gemma-4-12b`** *(dense)* | `22.37 s` (`45.77`) | `4,928 GF` (`21.6%`) → `3.94 s` | `17,395 GF` (`76.3%`) → `13.92 s` | `0 GF` (`0%`) → `0.00 s` | `4.51 s` (`20.2%`, SWA+global attn + norms) | `0.00 s` | **`79.8%`** |
| **`Gemma-4-26B-A4B`** | `8.47 s` (`120.93`) | `2,274 GF` (`34.4%`) → `1.58 s` | `1,096 GF` (`16.6%`) → `0.76 s` | `2,923 GF` (`44.2%`) → `2.98 s` | `3.15 s` (`37.2%`, 25 SWA + 5 global attn + norms) | `2.98–3.94 s` *(at 3.7–2.8 GB/s)* | **`27.6%`** |
| **`Qwen3.6-35B-A3B`** | `8.25 s` (`124.08`) | `2,628 GF` (`50.2%`) → `1.98 s` | `258 GF` (`4.9%`) → `0.19 s` | `2,062 GF` (`39.4%`) → `2.10 s` | `3.98 s` (`48.2%`, GDN `0.82 s` + attn + I/O wait) | **`5.11–6.84 s`** | **`26.3%`** |
| **`Qwen4-35B-A3B`** | `23.70 s` (`43.21`) | `2,628 GF` (`43.8%`) → `1.88 s` | `258 GF` (`4.3%`) → `0.18 s` | `2,062 GF` (`34.4%`) → `2.10 s` | **`19.54 s`** (`82.4%`, HC loop + GDN + PLE `4.1 s` + attn) | **`6.08–7.30 s`** *(at 3.0–2.5 GB/s)* | **`8.7%`** |
| **`Qwen3-Next-80B-A3B`** | `22.15 s` (`46.22`) | `3,154 GF` (`45.3%`) → `2.37 s` | `309 GF` (`4.4%`) → `0.23 s` | `3,092 GF` (`44.5%`) → `3.16 s` | **`16.39 s`** (`74.0%`, NVMe waves + GDN `1.04 s` + rtr) | **`12.26–16.43 s`** | **`11.7%`** |

*\*Baseline sources: `Qwen3.5-4B` from issue `#246` (`7,407.72 ms`); `Gemma-4-12b` from `docs/research/2026-12-23-gemma12b-bucket.md:50`; `Gemma-4-26B-A4B` from `docs/research/2026-12-23-gemma26b-bucket.md:28`; `Qwen3.6-35B-A3B` from `docs/research/2026-12-23-qwen36-bucket.md:22`; `Qwen4-35B-A3B` from `docs/research/2026-12-23-qwen4-bucket.md:27` (post Mode-A prefetch + 16 KiB PLE); `Qwen3-Next-80B-A3B` from `docs/research/2026-12-23-qwen3next-bucket.md:34` (and `docs/benchmarks/partial-mode-a-prefetch.md:52–53`: `22.0–23.5 s`).*

### 1.3 Root-Cause Surprise on `Qwen4-35B-A3B`: Why `prefill.ssm.attn_gpu` Is `9.5 s`

In `docs/research/2026-12-23-qwen4-bucket.md:199`, `prefill.ssm.attn_gpu` consumes `~9.5 s` (`39%`) of the `23.7 s` prefill, which might superficially look like a GDN or dense-projection bottleneck. Code inspection of `src/core/qwen4exp_ssm.cpp:192–246` reveals a much larger culprit:
- All 30 SSM layers execute `hc->mix_fused` (`lines 192–196`), `hc->update_fused` (`lines 230–239`), and `hc->mix_fused` (`lines 242–246`) inside a **`for (uint32_t t = 0; t < M; ++t)` loop**, encoding **3,072 separate single-token Metal dispatches per layer = 92,160 Metal kernel dispatches per 1,024-token chunk** (against only `0.92 s` of actual GDN scan and `1.47 s` of `attn_qkv_gate`/`ssm_out` GEMM).
- Batching Hyper-Connection mix/update across `M` tokens in Metal requires **zero extra RAM**, **zero SSD bundle**, and attacks ~6–7 s of wall time directly — whereas ANE does not touch HC and can save at most `1.4 s` (`1.06×`).

---

## 2. True Amdahl Speedup Ceiling & Concurrency Analysis (ANE + Metal + NVMe)

### 2.1 Can ANE Execute Concurrently with Metal GPU and NVMe `pread`?

**Yes at the hardware/API level, with severe data-dependency limits at the transformer-layer level:**
1. **Hardware & CoreML concurrency:** Apple M1's 16-core ANE, 8-core Metal GPU, and NVMe DMA controller are physically independent execution engines sharing the 128-bit LPDDR4X-4266 fabric (`68.25 GB/s`). CoreML's `[MLModel predictionFromFeatures:options:completionHandler:]` (macOS SDK `CoreML/MLModel.h:87–98`) or calling `predict()` on a dedicated worker thread with `MLComputeUnitsCPUAndNeuralEngine` executes on `MLNeuralEngineComputeDevice` concurrently while the main thread encodes and commits Metal routed-MoE command buffers and `ExpertStreamer`'s 4 `F_NOCACHE` `pread` workers fill the alternate **Prefill Staging Ring** side.
2. **Zero-copy handoff works cleanly:** `src/metal/ane_shared_surface.mm:47–98` already proves zero-copy `CVPixelBuffer` (`kCVPixelFormatType_OneComponent16Half`) ↔ `IOSurface` ↔ `MTLBuffer` (`newBufferWithBytesNoCopy:`) ↔ `MLMultiArray` (`initWithPixelBuffer:shape:`).
3. **Where true intra-layer concurrency exists (and how small it is):**
   - **Shared expert / Gemma-4-26B parallel dense FFN vs. Routed MoE GEMM:** Both read post-attention `hidden` (after `ffn_norm` / `post_attention_norm`). ANE can run the shared/dense FFN (`0.06–0.26 s` total across all layers) **completely hidden behind** Metal's routed MoE gather-GEMM (`2.10–3.16 s`), saving `100%` of the Metal shared/dense FFN time (`0.18–0.76 s`) rather than only `(1 - Metal_TF / ANE_TF)` of it.
   - **Attention/GDN projections cannot overlap with the same layer's routed MoE:** Routed MoE depends on the attention/GDN output.
   - **Cross-layer micro-batch pipelining (splitting `M=1024` into `2 × 512` micro-chunks) fails on MoEs:**
     - On `Qwen3.6`, `Qwen4`, and `Qwen3-Next`, **GatedDeltaNet** (`30–36` layers) has a strict sequential token-to-token state recurrence from micro-chunk 0 to micro-chunk 1 (`ssm_state` cannot start chunk 1 until chunk 0 finishes GDN).
     - On **all four Mode-A MoEs**, processing two micro-chunks sequentially through the layer stack would double NVMe expert reads (`2× 11–41 GB`) unless both micro-chunks run breadth-first at layer `l` before moving to `l+1` — in which case micro-chunk 0's layer `l+1` attention cannot overlap with micro-chunk 1's layer `l` MoE without holding *two* layers of experts plus *two* full-chunk activation buffers simultaneously (breaking the `1280 MiB` **Prefill Staging Ring** cap).
4. **The NVMe Overlap Ceiling (crucial interaction with Mode-A prefetch):**
   - In `Gemma-4-26B`, `Qwen3.6`, and `Qwen4`, Mode-A whole-layer prefetch (`src/core/gemma4moe_runner.cpp:470–489`, `src/core/qwen35moe_runner.cpp:608–618`) **already hides NVMe expert I/O behind layer `l`'s GPU compute** (`T_layer = max(T_compute, T_nvme)`).
   - Once ANE shrinks `T_compute` below `T_nvme`, further compute speedup produces **zero wall-time gain** — it merely converts hidden prefetch I/O into exposed `moe.io_wait`!
   - On `Qwen3-Next-80B-A3B` (`856 MB/layer`, `401/512` slots prefetched during attention/GDN in `#229`), `docs/benchmarks/partial-mode-a-prefetch.md:53` already measured `1,717 ms` exposed tail wait + `7,797 ms` contended `moe.prefill_attn_gpu` (`23.46 s` total). Speeding up `attn/GDN` projections on ANE (`-1.6 s`) leaves the 401-expert background prefetch incomplete when Wave 0 begins, immediately exposing that `~1.0–1.5 s` as `moe.io_wait`!

### 2.2 Per-Model Amdahl Speedup Ceiling Table (`M = 1024`)

Computed at live-calibrated ANE `4.17 TFLOP/s` (from `#246`) and optimistic `5.05 TFLOP/s` (from `#214`), accounting for `~0.5 ms/layer` synchronization overhead (`2` `IOSurface` boundaries/layer) and the Mode-A NVMe floor:

| Model | Metal `M=1024` (s) | Dense Proj Savings: Seq ANE (`4.17 TF`) | Dense Proj Savings: Conc. ANE+Metal (`4.17 TF`) | Compute-Only Time (Seq / Conc.) | NVMe Mode-A Floor (`@3.35–2.5 GB/s`) | **True Effective Speedup (`4.17 TF`, Conc.+NVMe)** | Optimistic Ceiling (`5.05 TF`, Peak NVMe) | Clears `≥ 1.3×` Bar? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Qwen3.5-4B` (24/32L)** | `7.41` | `2.94 s` | `2.94 s` | `4.47 s` | `0.00 s` | **`1.66×`** *(measured `#246`)* | `1.80×` | **YES** *(shipped)* |
| **`Qwen3.5-4B` (32/32L)** | `7.41` | `3.85 s` | `3.85 s` | `3.56 s` | `0.00 s` | **`2.08×`** | `2.31×` | **YES** |
| **`Gemma-4-12b` (48/48L)** | `22.37` | `12.48 s` | `12.48 s` | `9.89 s` | `0.00 s` | **`2.26×`** *(OOM — cannot fit!)* | `2.57×` *(OOM)* | **NO (OOM)** |
| **`Gemma-4-12b` (14/48L fit)** | `22.37` | `3.64 s` | `3.64 s` | `18.73 s` | `0.00 s` | **`1.19×`** | `1.22×` | **NO** |
| **`Gemma-4-26B-A4B`** | `8.47` | `1.52 s` | `1.78 s` | `6.95 / 6.69 s` | `2.98–3.94 s` | **`1.27×`** | `1.30×` | **NO** *(knife-edge + hurts decode)* |
| **`Qwen3.6-35B-A3B`** | `8.25` | `1.46 s` | `1.52 s` | `6.79 / 6.73 s` | `5.11–6.84 s` | **`1.21–1.23×`** | `1.26×` | **NO** |
| **`Qwen4-35B-A3B`** | `23.70` | `1.38 s` | `1.44 s` | `22.32 / 22.26 s` | `6.08–7.30 s` | **`1.06×`** | `1.07×` | **NO** |
| **`Qwen3-Next-80B-A3B`** | `22.15` | `1.75 s` | `1.81 s` | `20.40 / 20.34 s` | `12.26–16.43 s` | **`1.04–1.09×`** *(I/O re-exposure)* | `1.10×` | **NO** |

*Even under an idealized zero-time ANE (`∞ TFLOP/s` on all dense projections), the hard upper bound is `8.47 / (8.47 - 2.34) = 1.38×` on `Gemma-4-26B-A4B`, `8.25 / (8.25 - 2.17) = 1.36×` (or `1.21×` at `2.5 GB/s` NVMe) on `Qwen3.6-35B-A3B`, `1.10×` on `Qwen4-35B-A3B`, and `1.13×` on `Qwen3-Next-80B-A3B`.*

---

## 3. Memory Ledger, SSD Bundle Size, and CoreML Sub-agent Handoff Latency

### 3.1 Quantization Constraint on M1 ANE (`ADR-0010` Amendment / `#244`)

From `docs/research/ane-stage1b-golden-fixture.md:19–55` and the compiled `Qwen3.5-4B` bundle manifest on this host (`~/Library/Caches/m1infer/ane/c4f1904d22df868b2890df6e8db05472/bundle_manifest.json`):
- **M1 ANE rejects blockwise 4-bit/8-bit linear dequantization (`constexpr_blockwise_shift_scale`):** all `per_block=32` configs (`uint4`, `int4`, `int8`) silently fall back to `MLCPUComputeDevice`.
- **4-bit ANE-placed formats fail parity:** `palettize4_kmeans` (`0.5005 B/param`) and `linear_u4_per_channel` (`0.501 B/param`) stay on ANE but drop to `cos = 0.989–0.997` (`41–54/64` top-1) due to double-quantizing mixed-precision GGUFs (`Q5_K`/`Q6_K`/`Q8_0`/`F16`).
- **Production format is `linear_u8_per_channel` (`constexpr_affine_dequantize`):** 100% ANE-placed, `cos >= 0.99990`, zero k-means dependency, empirically **`1.00012 B/param`** on disk and in the **Memory Ledger** (`2,711.91M` params across 24 `Qwen3.5-4B` GDN layers → `2,712,244,872 B` = `2.526 GiB`).
- **Dual-residency tax:** Metal weights **must** remain pinned in RAM because `M=1` decode runs on Metal GPU (`54–61 GB/s`) and compiled `.mlmodelc` weights are opaque to Metal. Every byte of an **ANE Prefill Bundle** therefore subtracts **1:1** from the **Expert Cache** (on MoEs) or from **Prefix State** (on dense models) inside the `13.5 GiB` **Memory Ledger** (`src/core/qwen35_ane_executor.cpp:166–177`, `ADR-0006`).

### 3.2 Exact Memory Ledger & SSD Bundle-Size Table (`13.5 GiB` Ceiling)

Notes on bucket duplication: `src/core/ane_bundle.cpp:755–764` currently emits one standalone `.mlmodelc` per `(layer, bucket)` — so compiling all 6 default buckets (`{64, 128, 256, 512, 1024, 2048}`) multiplies both SSD and RAM by **`6×`** unless refactored to macOS 15+ multi-function `.mlpackage` weight sharing (where all buckets share one `weight.bin` per layer via `MLModelConfiguration.functionName`, like `pre_gdn`/`post_gdn` already do). The table below shows **1 bucket** (or multi-function shared weights) and **3 buckets** (`{256, 512, 1024}` unshared):

| Model | Pinned Metal Weights | Ring + Scratch + PrefixCap (+ PLE) | Baseline **Expert Cache** / Prefix Headroom | ANE 1-Bucket `linear_u8` (RAM & SSD) | ANE 1-Bucket 4-bit *(fails `#244`)* | ANE 3-Bucket `u8` *(unshared `ane_bundle.cpp`)* | **Post-ANE Expert Cache (`u8`, 1-bkt)** | Expert Coverage Delta & Decode Impact |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Qwen3.5-4B` (24L / 32L)** | `2.70 GiB` | `0.50 GiB` scratch | `10.30 GiB` Prefix | `2.53 / 3.32 GiB` (`2.71 / 3.57 GB`) | `1.26 / 1.66 GiB` | `7.58 / 9.97 GiB` | `7.77 / 6.98 GiB` Prefix | **Safe** (`0.00%` decode loss, `#246`) |
| **`Gemma-4-12b` (48L)** | `8.00 GiB` *(+0.43 MTP)* | `0.55 GiB` scratch | `4.52 GiB` Prefix | **`10.15 GiB`** (`10.90 GB`) | `5.08 GiB` | `30.45 GiB` | **OOM (`-5.63 GiB`)** *(4-bit: `-0.56 GiB` OOM!)* | **Cannot fit** inside `13.5 GiB` ledger or `16 GiB` RAM |
| **`Gemma-4-26B-A4B` (30L)** | `2.40 GiB` | `1.03 + 0.35 + 1.75 = 3.13 GiB` | **`7.96 GiB`** (`77.6%` of exp) | **`1.53 GiB`** (`1.65 GB`) | `0.77 GiB` | `4.60 GiB` | **`6.43 GiB`** (`62.7%` of exp) | **`-19.2%` Expert Cache** → regresses decode (`7.45–8.10` vs `8.5` floor) |
| **`Qwen3.6-35B-A3B` (40L)** | `1.60 GiB` | `0.80 + 0.35 + 1.75 = 2.90 GiB` | **`8.88 GiB`** *(MTL cap; raw `9.00`, `55.7%`)* | **`1.31 GiB`** (`1.41 GB`) | `0.66 GiB` | `3.94 GiB` | **`7.69 GiB`** (`48.2%` of exp) | **`-13.4%` vs cap** (`-14.6%` raw) → hurts decode (`9.90` vs `10.5` floor) |
| **`Qwen4-35B-A3B` (40L)** | `2.57 GiB` | `0.91 + 0.35 + 1.75 + 0.13 PLE = 3.14 GiB` | **`7.80 GiB`** (`45.9%` of exp) | **`1.31 GiB`** (`1.41 GB`) | `0.66 GiB` | `3.94 GiB` | **`6.48 GiB`** (`38.1%` of exp) | **`-16.8%` Expert Cache** → hurts decode (`6.33` vs `7.8` floor) |
| **`Qwen3-Next-80B-A3B` (48L)** | `1.65 GiB` | `1.25 + 0.35 + 1.75 = 3.35 GiB` | **`8.50 GiB`** (`22.2%` of exp) | **`1.58 GiB`** (`1.69 GB`) | `0.79 GiB` | `4.73 GiB` | **`6.93 GiB`** (`18.1%` of exp) | **`-18.5%` Expert Cache** → severe miss spike on 512-expert decode (`5.26` vs `6.28` floor) |

*Note on `AneSharedSurface` scratch (`src/core/qwen35_ane_executor.cpp:36–59`):* `Qwen35AneExecutor` currently allocates 8 `IOSurface`s **per layer** (`~48 MiB/layer` at `M=1024`, `~1.15 GiB` across 24 layers if not shared across layers!). Sharing one set of `AneSharedSurface` ping-pong buffers across layers drops this to `~48–96 MiB` total — important housekeeping even for `Qwen3.5-4B`, and on MoEs per-layer surfaces would consume another `1.4–2.3 GiB`!

*Empirical decode sensitivity to Expert Cache shrinkage:* In `docs/benchmarks/cross-engine-matrix-2026-12-24.md:19–34`, reducing `bmoe`'s Expert Cache from `10 GiB → 4 GiB` dropped `Qwen3.6-35B-A3B` hit rate from `0.94 → 0.82` and decode from `15.73 → 10.91 tok/s` (**−30.6%**), and `Qwen3-Next-80B-A3B` from `9.13 → 6.72 tok/s` (**−26.4%**). All four MoEs are currently **below their decode floor** (`Gemma-4-26B` `7.45–8.10 < 8.5`, `Qwen3.6` `9.90 < 10.5`, `Qwen4` `6.33 < 7.8`, `Qwen3-Next` `5.26–5.85 < 6.28`), so trading `13–19%` of Expert Cache for `1.04–1.27×` prefill directly works against the spec's decode-first priority.

### 3.3 Measured CoreML `.mlmodelc` Load/Unload Time & E5RT Specialization Trap During Sub-agent Handoff

To measure real **Model-Swap Turn** / **Sub-agent Handoff** cost on this M1 (`macOS 26.6.2`), we ran an isolated Objective-C++ `CoreML.framework` probe loading `blk_{0,1,2,4}_m1024.mlmodelc` (`113.0 MB/layer`, `2` functions: `pre_gdn`, `post_gdn`, `MLComputeUnitsCPUAndNeuralEngine`) from the existing `Qwen3.5-4B` bundle in `~/Library/Caches/m1infer/ane/c4f1904d22df868b2890df6e8db05472/layers/`:

| Probe Trial (Apple M1, macOS 26.6.2) | Load Total | Load / Layer | Unload Total | Unload / Layer | What Happened |
|---|---:|---:|---:|---:|---|
| 1 layer (`blk_0`, cold E5RT cache) | **`15,532.7 ms`** | **`15.53 s`** | `2.1 ms` | `2.1 ms` | `ANECompilerService` specialized `blk_0` into `~/Library/Caches/<bin>/com.apple.e5rt.e5bundlecache` |
| 1 layer (`blk_0`, warm E5RT cache) | **`46.7 ms`** | **`46.7 ms`** | `2.7 ms` | `2.7 ms` | Cache hit — instant ANE load |
| 4 layers (`blk_{0,1,2,4}`, 1 warm + 3 cold) | **`46,698.4 ms`** | `15.55 s` *(per cold L)* | `6.5 ms` | `1.6 ms` | 3 uncached layers × `~15.55 s` each |
| 4 layers (`blk_{0,1,2,4}`, all warm) | **`122.7 ms`** | **`30.7 ms`** | `13.8 ms` | `3.4 ms` | Warm multi-layer reload |
| Fresh process (`blk_0`, different binary name) | **`15,745.3 ms`** | **`15.75 s`** | — | — | E5RT cache is scoped per binary name (`~/Library/Caches/<binary-name>/com.apple.e5rt.e5bundlecache`) |

**Two critical findings for Sub-agent Handoff & ADR-0010:**
1. **Warm handoff is fast:** When `~/Library/Caches/m1infer/com.apple.e5rt.e5bundlecache` (`576 KiB` for 24 `Qwen3.5-4B` layers) is warm, loading 24–48 layers takes **`0.74–1.47 s`** (`~31 ms/layer`) and unloading takes **`0.08–0.16 s`** (consistent with `#246`'s measured `POST /unload`: `3,028 MiB → 13 MiB` in `0.2 s`). This easily fits inside the `< 5 s` cold-load / **Sub-agent Handoff** budget.
2. **Cold E5RT specialization is a hidden `15.5 s/layer` landmine:** Even though `m1infer pack --ane` pre-compiles `.mlpackage → .mlmodelc` via `[MLModel compileModelAtURL:error:]`, macOS does **not** populate `com.apple.e5rt.e5bundlecache` until the first `[MLModel modelWithContentsOfURL:configuration:error:]` with `MLComputeUnitsCPUAndNeuralEngine`. For 30–48 MoE layers, a single cold cache miss (first serve after `pack`, macOS update, or E5RT cache eviction when rotating multiple large models) stalls live serving for **`7.8–12.4 minutes`** (`465–746 s`) while spawning `ANECompilerService` outside the **Memory Ledger**!
   - **Actionable fix for existing `Qwen3.5-4B` (`ADR-0010`):** Add a sequential 1-layer-at-a-time `[MLModel modelWithContentsOfURL:]` warm-up + immediate release pass at the end of `m1infer pack --ane` (using the same `m1infer` binary so it populates `~/Library/Caches/m1infer/com.apple.e5rt.e5bundlecache` offline).

---

## 4. Apple AMX (`Accelerate` / `cblas` / `BNNS`) Overlap Assessment on M1 UMA

### 4.1 Hardware & API Constraints on Base M1

- **Single shared AMX unit:** Base M1 has one AMX coprocessor shared across the 4 Firestorm P-cores (`~1.64 TFLOP/s` FP32 via `cblas_sgemm`; `corsix/amx`, `docs/research/m1-prefill-ceilings.md:28,63`).
- **Unified Memory contention (`68.25 GB/s` ceiling):** CPU (AMX + NEON), 8-core GPU (Metal), 16-core ANE, and NVMe DMA all share a single 128-bit LPDDR4X-4266 bus (`68.25 GB/s` theoretical, `~60–62 GB/s` sustained practical). Running bandwidth-heavy AMX kernels concurrently with Metal GPU kernels is **strictly zero-sum** on memory bandwidth and thrashes M1's System Level Cache (SLC).
- **Format mismatch (`cblas` FP32-only; `BNNS` lacks GGUF K/IQ-quants):** Public BLAS (`cblas_sgemm` / `cblas_sgemv`) operates on dense FP32 arrays only. `BNNS` / `BNNSGraph` (`Accelerate.framework` `bnns.h`) supports `BNNSDataTypeFloat16` and `BNNSDataTypeInt8`, but **not** GGUF's `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ4_NL`/`IQ3_S` block layouts — requiring either on-the-fly CPU dequantization or an extra FP16/FP32 weight copy in RAM.

### 4.2 Quantitative Evaluation by Candidate Workload

| Candidate AMX/CPU Workload | Current Metal Cost | AMX / `Accelerate` Reality on M1 | Net Speedup & Verdict |
|---|---:|---|---|
| **1. `M=1` Decode dense projections / `output.weight` / `nextn` head** | `54–61 GB/s` (`79–89%` of M1 DRAM peak, `small-m-gemv-budget.md:48–53`); `output.weight` = `4.99 ms` | Already **empirically measured in our own repo (`docs/benchmarks/qwen4exp-nextn-budget-gate.md:96–100`)**: `Qwen4ExpNextnHead` using `Accelerate` `cblas_sgemv` took **`18.38 ms`** for `blk.40` body vs **`~4.5 ms`** on Metal (**4.1× slower**) and **`343.75 ms`** for `output.weight` (`Q6_K` dequant + `cblas_sgemv`) vs **`4.99 ms`** on Metal (**69× slower**). | **NO-GO** (`4×–69×` slower + saturates UMA bus) |
| **2. `M=1` Decode shared expert / Gemma parallel dense FFN overlapped with Metal MoE** | `joined_shared` = `3.3%` (`~9 ms/tok` on Gemma-4-26B, `gemma26b-bucket.md:59`); `moe.tail` = `1.3–2.2%` (`~2–3 ms/tok` on Qwen) | (a) Metal `moe_*_gemv` already draws `31–60 GB/s` (`moe-m1-gemv-opt.md:40–48`) while NVMe DMA draws `~3 GB/s` — zero spare DRAM bandwidth for CPU AMX (`569 MB` `Q8_0` or `2.14 GB` FP32 duplicate on Gemma). (b) Handing off to CPU per layer **breaks the joined command buffer** (`#91`/`#221`), re-introducing `~1–2 ms` commit/wait × 30–40 layers = **`+30–80 ms/tok` regression** (4–10× larger than the `3–9 ms/tok` shared branch!). | **NO-GO** (net regression from UMA contention + sync) |
| **3. Router (`ffn_gate_inp`) GEMV/GEMM & host top-k** | `M=1` decode: `0.1%` (`0.4–1.1 ms/tok` across all 4 MoEs); `M=1024` prefill: `~0.11 s` GEMM (`0.5%`) + `0.21 s` host top-k (`0.9%` on Qwen3-Next, `partial-mode-a-prefetch.md:53`) | Even though `ffn_gate_inp.weight` is already `F32` (`1.4–4.0 MB/layer`), the entire router GEMV + top-k is **`< 0.2%` of decode** and **`~1.4%` of prefill** (well below the 2% noise bar). Note: parallelizing the host top-k softmax/partial-sort on P-cores (pure NEON/multi-thread, not AMX) can trim `~100 ms` (`~0.5%`) on Qwen3-Next, not worth a sync boundary. | **NO-GO** (negligible Amdahl share) |
| **4. `M=2..5` Speculative Verify (`K=1..4` MTP / draft verify)** | `M=2..5` Metal K-quant GEMV drops to `100–191 GMAC/s` (`small-m-gemv-budget.md:85–92`); `Qwen4` `M=2` is `2.57×` `M=1` due to falling off the `M=1` GEMV fast path (`qwen4exp-nextn-budget-gate.md:118–120`) | At `M=2..5`, arithmetic intensity is still only `4–10 FLOPs/param` (completely memory-bandwidth bound at `68.25 GB/s`). The `2.57×` verify cliff in `#240` is caused by falling back to 64-row tiled `moe_gate_up_gemm` and 3-pass WY GDN — fixing that directly in Metal (`M=2..4` batched `moe_*_gemv` + sequential GDN) keeps zero sync barriers and stays inside the `13.5 GiB` ledger without FP32 weight duplication. | **NO-GO** (fix Metal `M=2..4` kernel instead) |
| **5. `M=1024` Prefill concurrent AMX (Gemma parallel dense FFN vs Metal MoE)** | `0.76 s` (`8.9%` of `8.47 s`) on `Gemma-4-26B`; `0.18–0.23 s` (`0.8–2.3%`) on Qwen MoEs | High arithmetic intensity avoids DRAM saturation, so AMX FP32 (`~1.5 TFLOP/s`) could theoretically hide `~0.6–0.7 s` (**`~1.08×`**) on `Gemma-4-26B` ONLY — at the cost of either `2.14 GiB` FP32 weight duplication (`-27%` Expert Cache) or CPU `Q8_0→F32` dequant overhead + 30 per-layer CPU↔GPU syncs + competing for the 4 Firestorm P-cores with `ExpertStreamer`'s 4 `pread` I/O workers and M1's shared thermal/power envelope. | **NO-GO** (`≤ 1.08×` max, high RAM/complexity cost) |

---

## 5. Recommendations & Concrete Follow-Ups

1. **Close the door on ANE for all 4 MoEs and `Gemma-4-12b` on 16 GB M1:**
   - Do not spend engineering time extending `ane_mil_writer.cpp` / `ane_bundle.cpp` to `Gemma-4-26B-A4B`, `Qwen3.6-35B-A3B`, `Qwen4-35B-A3B`, `Qwen3-Next-80B-A3B`, or `Gemma-4-12b`. Amdahl's Law (`8.7–27.6%` dense wall time), Mode-A NVMe floors (`5.1–16.4 s`), and `13.5 GiB` **Memory Ledger** constraints (`-13% to -19%` **Expert Cache** on decode-starved MoEs; `18.15 GiB` OOM on `Gemma-4-12b`) make all five structurally net-negative or sub-threshold (`1.04–1.27×`).
2. **Close the door on CPU/AMX (`Accelerate` / `BNNS`) compute overlap:**
   - Keep `Accelerate` strictly for CPU reference tests (`src/core/CMakeLists.txt:55`). All production MoE decode, small-M verify (`M=2..4`), and prefill compute should stay 100% on Metal GPU to preserve joined command buffers and avoid UMA bandwidth contention.
3. **Keep & sharpen ANE for dense `≤ 6–7B` sub-agents (e.g., `Qwen3.5-4B`):**
   - **Offline E5RT cache warm-up in `m1infer pack --ane`:** Load and immediately release each compiled `.mlmodelc` layer once inside `m1infer pack --ane` so `~/Library/Caches/m1infer/com.apple.e5rt.e5bundlecache` is populated offline, eliminating the measured `15.5 s/layer` (`~6.2 min` for 24 layers) cold-specialization stall on first serve.
   - **Shared `AneSharedSurface` pool across layers:** Refactor `Qwen35AneExecutor` (`src/core/qwen35_ane_executor.cpp:18–60`) to reuse one shared set of `IOSurface` buffers across layers instead of allocating 8 surfaces per layer.
   - **Optional `+8` full-attention layers on `Qwen3.5-4B`:** Adding the remaining 8 full-attention layers (`+0.80 GiB` RAM/SSD, total `3.32 GiB` ANE + `2.70 GiB` Metal = `6.02 GiB`) lifts `Qwen3.5-4B` Cold Prefill from `1.66×` toward `~2.08×` (`~287 tok/s`), making it an even faster dense sub-agent.
4. **Higher-ROI prefill lever uncovered for `Qwen4-35B-A3B`:**
   - Batch the per-token `HyperConnection` `mix_fused` / `update_fused` loops in `src/core/qwen4exp_ssm.cpp:192–246` (currently **92,160** single-token Metal dispatches per 1024-token chunk) into batched `M`-token Metal kernels — zero extra RAM, zero SSD bundle, directly attacking the `9.5 s` `prefill.ssm.attn_gpu` stage.

---

## Sources & Primary Evidence

1. **Local GGUF binary headers** (`/Users/justin/models/gguf/*.gguf`), parsed directly for exact tensor counts, shapes, quantization types, and byte sizes of all 6 models.
2. **Local compiled ANE bundle & live macOS 26.6.2 CoreML probe:** `~/Library/Caches/m1infer/ane/c4f1904d22df868b2890df6e8db05472/bundle_manifest.json` (`2,712,244,872 B` across 24 GDN layers = `1.00012 B/param`), `~/Library/Caches/m1infer/com.apple.e5rt.e5bundlecache` (`576 KiB`), and live `[MLModel modelWithContentsOfURL:configuration:error:]` cold (`15.53–15.75 s/layer`) vs warm (`30.7–46.7 ms/layer`, unload `1.6–3.4 ms/layer`) timing on Apple M1.
3. **macOS 26.6.2 SDK Headers (primary API contracts):** `/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/Frameworks/CoreML.framework/Headers/{MLModel.h,MLModelConfiguration.h,MLModelAsset.h,MLComputePlan.h}` and `Accelerate.framework/Frameworks/vecLib.framework/Headers/BNNS/bnns.h`.
4. **Repository Architecture & Code:** `docs/adr/0006-memory-ledger-and-model-coordinator.md`, `docs/adr/0010-native-offline-ane-prefill-bundle.md`, `src/core/ane_bundle.cpp`, `src/core/ane_mil_writer.cpp`, `src/core/qwen35_ane_executor.cpp`, `src/metal/ane_layer_model.mm`, `src/metal/ane_shared_surface.mm`, `src/core/expert_streamed.cpp`, `src/core/expert_streamed_loader.cpp`, `src/core/gemma4moe_runner.cpp`, `src/core/qwen35moe_runner.cpp`, `src/core/qwen4exp_ssm.cpp`, `src/core/qwen4exp_metal_runner.cpp`.
5. **Repository Benchmarks & Research Notes:** `docs/research/2026-12-23-ane-prefill-spike.md` (`#214`), `docs/research/ane-stage1b-golden-fixture.md` (`#244`), issue `#246` (`Qwen3.5-4B` live `1.658×` ANE gate), `docs/research/m1-prefill-ceilings.md` (`#3`), `docs/research/2026-12-23-{gemma26b,qwen36,qwen4,qwen3next,gemma12b,qwen35}-bucket.md`, `docs/benchmarks/partial-mode-a-prefetch.md` (`#229`), `docs/benchmarks/gdn-prefill-opt.md` (`#231`), `docs/benchmarks/gemm-throughput.md` (`#115`/`#118`), `docs/benchmarks/moe-gemm-isolation.md` (`#220`), `docs/benchmarks/moe-m1-gemv-opt.md` (`#227`), `docs/benchmarks/small-m-gemv-budget.md` (`#194`), `docs/benchmarks/qwen4exp-nextn-budget-gate.md` (`#240`), `docs/benchmarks/cross-engine-matrix-2026-12-24.md` (`#219`).
6. **External Primary Apple & Hardware Documentation:**
   - Apple Developer Documentation, *MLModelConfiguration.functionName* / *MLModelAsset* / *MLComputePlan*: https://developer.apple.com/documentation/coreml/mlmodelconfiguration
   - Apple Machine Learning Research, *Deploying Transformers on the Apple Neural Engine*: https://machinelearning.apple.com/research/neural-engine-transformers
   - Apple Developer Documentation, *Accelerate BLAS (`cblas_sgemm`)* & *BNNS*: https://developer.apple.com/documentation/accelerate/blas
   - `corsix/amx`, *Apple AMX Instruction Set Documentation*: https://github.com/corsix/amx
   - `maderix/ANE`, *Apple Neural Engine Reverse Engineering & Benchmarks*: https://github.com/maderix/ANE
   - Philip Turner, *metal-benchmarks* (Apple M1 `apple7` ALU & memory ceilings): https://github.com/philipturner/metal-benchmarks
