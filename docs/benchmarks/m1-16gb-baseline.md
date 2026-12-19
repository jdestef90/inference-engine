# Apple M1 (16 GB) Baseline Benchmark Report

**Date:** 2026-12-12  
**Ticket:** [Benchmark current llama-server, bmoe, and llama-swap baseline on M1 16 GB](https://github.com/jdestef90/inference-engine/issues/2)  
**Benchmark Script:** [`scripts/benchmark_baseline.py`](../../scripts/benchmark_baseline.py)  
**Raw Telemetry:** [`docs/benchmarks/m1-16gb-baseline.json`](m1-16gb-baseline.json)

---

## 1. Environment & Binary Inventory

| Component | Exact Version / Detail |
|---|---|
| **Hardware** | Apple M1 (8-core CPU: 4P/4E, 8-core GPU Metal 4, 16-core ANE), 16 GiB Unified Memory (~68.25 GB/s bandwidth) |
| **OS** | macOS 26.6.2 (Build `25G83`) |
| **Storage** | APFS SSD, 100 GiB available (`/`) |
| **`llama-server` / `llama-bench`** | `/Users/justin/llama-nightly/llama-server` (`1.1.1-dev`, build `13171`, commit `88405c1af`, AppleClang `21.0.0.21000101`) |
| **`bmoe-server-0.55.1` / `bmoe-cli`** | `/Users/justin/.local/bin/bmoe-server-0.55.1` (`0.55.1`, opt bundle `/Users/justin/.local/opt/bmoe-0.55.1/`) |
| **`llama-swap`** | `/opt/homebrew/bin/llama-swap` (`v281`, `510e87a`, built `2026-12-11T06:22:22Z`), listening on `0.0.0.0:8080` |
| **Initial System Memory** | `vm.swapusage`: `155.56M used` / `1024.00M total`, `memory_pressure -Q`: `93%` free |

---

## 2. Active Model & `llama-swap.yaml` Configuration Inventory

All 6 distinct models configured in `/Users/justin/llama-swap.yaml` (`Gemma-4-26B-A4B-Code` is a sampling-parameter alias of `Gemma-4-26B-A4B`; `LFM3-Omni` is multimodal and out of scope for v1 text benchmarks):

| Model ID | Backend | File Size | GGUF Arch | Layers | Attention / SSM Structure | MoE (Total / Active) | `llama-swap.yaml` Key Flags |
|---|---|---:|---|---|---|---:|---|
| **`Qwen3.5-4B`** | `llama-server` | 2.71 GiB | `qwen35` | 32 | Hybrid: 24 SSM (`GatedDeltaNet`, `full_attention_interval=4`) + 8 full attn (`16Q/4KV`, `d=256`) | Dense | `--ctx-size 262144 -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 512 --spec-type ngram-mod --cache-ram 0 --cache-reuse 0` |
| **`Gemma-4-12b`** | `llama-server` | 8.61 GiB total (8.0G + 167M mmproj + 444M mtp) | `gemma4` | 48 | Hybrid SWA (`window=1024`, `8KV`, `d=256`) + global (`1KV`, `d=512`), 5:1 pattern | Dense | `--ctx-size 196608 -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 512 --spec-type draft-mtp,ngram-mod --cache-ram 0 --cache-reuse 0` |
| **`LFM3-Omni`** *(v1 out of scope)* | `llama-server` | 1.50 GiB (1.0G + 483M mmproj) | `lfm3` | 24 | Hybrid (`head_count_kv` alternating 0/4, `window=256`) | Dense | `--ctx-size 32768 -ctk q8_0 -ctv q8_0 -fa on --cache-ram 0 --cache-reuse 0` |
| **`Gemma-4-26B-A4B`** | `bmoe-server-0.55.1` | 12.68 GiB | `gemma4` | 30 | Hybrid SWA (`window=1024`, `8KV`, `d=256`) + global (`2KV`, `d=512`), 5:1 pattern | 128 / 8 | `--auto --overlap --cache-mb auto --ctx-size 262144 -ctk q8_0 -ctv q8_0 --ctx-checkpoints 2` *(filters override `temp=1.0`)* |
| **`Qwen3.6-35B-A3B`** | `bmoe-server-0.55.1` | 18.35 GiB | `qwen35moe` | 41 | Hybrid: 31 SSM (`full_attention_interval=4`) + 10 full attn (`16Q/2KV`, `d=256`) | 256 / 8 | `--auto --overlap --cache-mb 6656 --ctx-size 196608 -ctk q8_0 -ctv q8_0 --ctx-checkpoints 2` |
| **`Qwen4-35B-A3B`** | `bmoe-server-0.55.1` | 30.83 GiB (2 shards) | `qwen4exp` | 41 | Hybrid: 30 SSM + 11 full attn (`16Q/2KV`, `d=256`) + `indexer` + per-layer input | 256 / 8 | `--auto --overlap --cache-mb auto --ctx-size 131072 -ctk q8_0 -ctv q8_0 --ctx-checkpoints 2` |

### `bmoe-cli --plan` Hardware Planner Summaries

- **`Gemma-4-26B-A4B`**: `moe-stream on`, `ubatch=512`, `prefill-device=MTL0`, `dense-weights=pinned` (2459 MiB locked), `experts=5356 MiB` cache (51% of expert set, 96% measured replay hit rate), `storage-rate=3.7 GiB/s` (4 lanes, 2117 KiB slice), `memory held=8661 of 12959 MiB holdable` (`4920 MiB` locked), device stage `4.4s`.
- **`Qwen3.6-35B-A3B`**: `experts-stream`, `--cache-mb 6656` override, `prefill-device=MTL0`, `dense-weights=pinned`, device stage `3.8s`.
- **`Qwen4-35B-A3B`**: `experts-stream`, `ubatch=1024`, `prefill-device=MTL0` (`4.1x` host matmul rate at 512 tokens), `dense-weights=pinned` (2324 MiB locked, 2 embedding tables `11259 MiB` left `mmap`), `memory-ledger=6175 of 13140 MiB holdable` (`4114 MiB` locked), `storage-rate=2.3–3.0 GiB/s`, `decode-cost compute x1.44`, device stage `3.9s`.

---

## 3. Cold-Prompt Prefill & Decode Sweep (`llama-swap` Live API)

Prompts were generated deterministically with non-repetitive technical tokens and a unique per-run UUID nonce (`cache_n = 0`), `temperature = 0` (except `Gemma-4-26B-A4B`, where `llama-swap.yaml` `filters.setParams` forces `temperature=1.0`). Actual server `prompt_n` values were ~1.48K, ~5.92K, ~11.83K, and ~24.13K tokens.

| Model | `~1.5K` (`prompt_n`) | `~5.9K` (`prompt_n`) | `~11.8K` (`prompt_n`) | `~24.1K` (`prompt_n`) |
|---|---|---|---|---|
| **`Qwen3.5-4B`** (`llama-server`) | **205.0 pp t/s** · 7.21s TTFT · 16.0 tg t/s | **195.3 pp t/s** · 30.25s TTFT · 11.2 tg t/s | **184.3 pp t/s** · 64.12s TTFT · 10.0 tg t/s | **161.6 pp t/s** · 149.36s TTFT · 6.9 tg t/s |
| **`Gemma-4-12b`** (`llama-server`) | **62.2 pp t/s** · 24.23s TTFT · 9.6 tg t/s | **56.7 pp t/s** · 105.00s TTFT · 8.7 tg t/s | **49.5 pp t/s** · 240.39s TTFT · 7.9 tg t/s | *Skipped (>220s & 13% free)* |
| **`Gemma-4-26B-A4B`** (`bmoe`) | **78.7 pp t/s** · 19.27s TTFT · 8.9 tg t/s | **52.0 pp t/s** · 114.69s TTFT · 7.9 tg t/s | **37.4 pp t/s** · 318.24s TTFT · 7.1 tg t/s | *Skipped (>220s)* |
| **`Qwen3.6-35B-A3B`** (`bmoe`) | **132.4 pp t/s** · 11.19s TTFT · 11.3 tg t/s | **153.7 pp t/s** · 38.52s TTFT · 10.8 tg t/s | **160.9 pp t/s** · 73.51s TTFT · 9.4 tg t/s | **143.0 pp t/s** · 168.90s TTFT · 7.4 tg t/s |
| **`Qwen4-35B-A3B`** (`bmoe`) | **106.4 pp t/s** · 14.07s TTFT · 9.2 tg t/s | **125.0 pp t/s** · 47.50s TTFT · 8.2 tg t/s | **124.2 pp t/s** · 95.40s TTFT · 8.5 tg t/s | **124.0 pp t/s** · 194.74s TTFT · 8.3 tg t/s |

*Note: All models emitted `reasoning_content` tokens first (`ttft_first_token_ms` reported above); `content` tokens did not begin within the 64–128 token cap.*

---

## 4. Standalone `llama-bench` Baseline (Dense Models)

Run with `llama-swap` completely unloaded (`-fa 1 -b 2048 -ub 512 -t 4 -ngl 99 -r 2`), zero swap growth (`vm.swapusage` stayed constant at `215.00M used`):

| Model | KV Type | `pp1024` (t/s) | `pp4096` (t/s) | `pp8192` (t/s) | `pp16384` (t/s) | `tg128` (t/s) |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`** | `q8_0` | 208.77 ± 0.04 | 200.73 ± 0.07 | 190.52 ± 0.11 | 173.11 ± 0.10 | 17.73 ± 0.04 |
| **`Qwen3.5-4B`** | `f16` | — | 201.23 ± 0.36 *(+0.25%)* | — | — | 18.02 ± 0.03 *(+1.6%)* |
| **`Gemma-4-12b`** | `q8_0` | 68.15 ± 0.00 | 60.72 ± 0.09 | 54.35 ± 0.08 | 45.06 ± 0.04 | 6.44 ± 0.02 |
| **`Gemma-4-12b`** | `f16` | — | 61.24 ± 0.02 *(+0.86%)* | — | — | 6.84 ± 0.02 *(+6.2%)* |

**Key takeaway:** `Gemma-4-12b` with `draft-mtp,ngram-mod` in `llama-server` decoded at **7.91–9.55 tok/s** (+23% to +48% vs raw `llama-bench` `6.44 tok/s`), at the cost of holding the 444 MiB MTP draft model and 167 MiB mmproj in RAM.

---

## 5. Warm-Prefix / Multi-Turn & Branched-Prefix Reuse (Same Model, No Swap)

Measured using a fixed ~5.95K-token system+document prefix (`Turn 1` cold), a linear `Turn 2` follow-up (`+~45` tokens), and a `Turn 3` branched follow-up that replaces `Turn 1`+`Turn 2` with a different question on the exact same ~5.95K prefix:

| Model | Turn 1 Cold TTFT (`cache_n`) | Turn 2 Linear Warm TTFT (`cache_n`) | Turn 3 Branched Warm TTFT (`cache_n`) | Linear Speedup | Branched Speedup |
|---|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`** | 30.54s (`0`) | **0.67s** (`5946`) | **0.52s** (`5925`) | **45.6×** | **58.7×** |
| **`Gemma-4-12b`** | 105.78s (`0`) | **2.35s** (`5968`) | **1.58s** (`5949`) | **45.1×** | **66.9×** |
| **`Gemma-4-26B-A4B`** | 116.50s (`0`) | **3.38s** (`5969`) | **2.62s** (`5950`) | **34.4×** | **44.4×** |
| **`Qwen3.6-35B-A3B`** | 40.56s (`0`) | **2.66s** (`5944`) | **37.12s (`0` — MISS)** | **15.2×** | **1.09× (MISS)** |
| **`Qwen4-35B-A3B`** | 48.69s (`0`) | **3.03s** (`5962`) | **50.92s (`0` — MISS)** | **16.0×** | **0.96× (MISS)** |

**Critical finding for Ticket #7:** On `bmoe-server-0.55.1` (`--ctx-checkpoints 2`), pure-attention `Gemma-4-26B-A4B` reused the 5.95K prefix on branched Turn 3, whereas **hybrid-SSM** `Qwen3.6-35B-A3B` and `Qwen4-35B-A3B` missed completely (`cache_n = 0`) and re-prefilled the entire 5.96K prompt. In contrast, `llama-server` on hybrid-SSM `Qwen3.5-4B` hit `cache_n = 5925` (`0.52s`).

---

## 6. Cold-Load & Model-Swap Latency (`llama-swap`)

### Cold-Load Latency (From Unloaded `{"running":[]}`, ~20-token prompt)

| Model | Total Cold-Load + TTFT | `bmoe` Model Load (`load_s`) | Startup / Probe + Tiny Prefill |
|---|---:|---:|---|
| **`Qwen3.5-4B`** | **3.76s** (3.94s wall) | — | ~3.2s spawn/load + ~0.5s prefill |
| **`Gemma-4-12b`** | **8.76s** | — | ~7.1s spawn/load + ~1.7s prefill |
| **`Qwen3.6-35B-A3B`** | **34.41s** (34.73s wall) | **18.28s** | ~14s spawn/hardware probes + ~2.1s prefill |
| **`Qwen4-35B-A3B`** | **36.98s** (37.37s wall) | **20.79s** | ~14s spawn/hardware probes + ~2.2s prefill |
| **`Gemma-4-26B-A4B`** | **40.15s** (40.16s wall) | **21.28s** | ~17s spawn/hardware probes + ~1.9s prefill |

### Cross-Model Swap & Post-Swap Warm-Prefix Penalty (~5.9K Prefix)

Because `llama-swap` kills and respawns child processes on every model switch, **100% of KV cache is lost** (`cache_n = 0`):

| Swap Pair | Step 1: Swap A → B (tiny prompt) | Step 2: Swap Back B → A (~5.9K prefix) | `cache_n` on Return | Penalty vs In-Slot Warm Turn |
|---|---:|---:|---:|---|
| **Pair A (Dense ↔ Dense):** `Qwen3.5-4B` ↔ `Gemma-4-12b` | 7.77s | **33.96s** | `0` | **50.7× slower** than 0.67s warm |
| **Pair B (MoE ↔ Dense):** `Gemma-4-26B-A4B` ↔ `Qwen3.5-4B` | 3.82s | **152.92s** (`load_s=20.29s`) | `0` | **45.2× slower** than 3.38s warm |
| **Pair C (MoE ↔ MoE):** `Qwen3.6-35B-A3B` → `Gemma-4-26B-A4B` | 40.38s (`load_s=21.58s`) | — | `0` | ~40s dead time before first token |

---

## 7. Memory, Footprint, Swap, & Pressure Telemetry (Inside 16 GB)

| Model | Peak RSS | Post-Load `footprint` | Peak Wired | Peak Compressed | Min Free % | Swap Delta |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`** | 7,765.8 MiB | 4,639.0 MiB | 9,633.2 MiB | 329.5 MiB | 37% | **0.0 MiB** |
| **`Gemma-4-12b`** | 11,360.2 MiB | 2,681.0 MiB *(mmap/GPU)* | **13,282.0 MiB** | 489.0 MiB | **13%** | **0.0 MiB** |
| **`Gemma-4-26B-A4B`** | 13,636.1 MiB | 11,264.0 MiB | 4,830.2 MiB | 1,771.6 MiB | 62% | **0.0 MiB** |
| **`Qwen3.6-35B-A3B`** | 12,384.0 MiB | 7,643.0 MiB | 4,227.0 MiB | 2,238.4 MiB | 63% | **0.0 MiB** |
| **`Qwen4-35B-A3B`** | 12,247.4 MiB | 7,619.0 MiB | 5,514.8 MiB | 2,164.7 MiB | 55% | **0.0 MiB** |

*(Note: `Gemma-4-12b` leaves almost no headroom — 13.28 GiB wired, 13% free — making concurrent residency with any other model impossible on 16 GB without explicit unload/eviction.)*

---

## 8. Concrete Targets for Downstream Tickets (#6, #7, #8)

To clear the **≥2× real-world TTFT improvement**, **≥1× decode tok/s**, and **zero swap thrashing** bar inside 16 GB:

1. **Warm-prefix & branched-prefix turns (Ticket #7):**
   - Preserve KV + SSM recurrent state across both linear and branched turns (`≤0.5s` on `Qwen3.5-4B`, `≤1.5s` on MoE models vs `37–51s` branched misses on `bmoe` hybrid-SSM).
   - Persist/reload compressed KV + SSM checkpoints across model switches so a 5.9K post-swap return drops from **33.96s → ≤17s** (`Qwen3.5-4B`, target **<2s**) and **152.92s → ≤76s** (`Gemma-4-26B-A4B`, target **<5s**).
2. **Model-switch / cold-load latency (Ticket #6 & #8):**
   - Eliminate `llama-swap` child-process respawns + `bmoe` hardware re-probing (**34.4–40.2s** → target **≤15–20s** cold load, and **<3s** for SSD-warmed/pre-mapped weights).
3. **Cold prefill throughput (Ticket #6 & #8):**
   - `Qwen3.5-4B` baseline is **161.6–205.0 pp t/s**; `Gemma-4-12b` is **49.5–62.2 pp t/s**; `Qwen3.6-35B-A3B` is **132.4–160.9 pp t/s**; `Qwen4-35B-A3B` is **106.4–125.0 pp t/s**; `Gemma-4-26B-A4B` is **37.4–78.7 pp t/s**. Any raw prefill gain on dense models requires ANE+GPU heterogeneous execution (per Ticket #3), while MoE prefill has headroom from larger physical batching and eliminating `MUL_MAT_ID` / KV-to-F16 barriers (per Ticket #4).
4. **16 GB Residency & Zero Swap:**
   - Must stay strictly within `0.0 MiB` swap delta and avoid `Gemma-4-12b`-style 13.28 GiB wired saturation when coexisting with the external multimodal engine.
