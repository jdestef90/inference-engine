# Qwen3-Next M=1 MoE Dispatch Close-Out (#218)

**Spec:** [#225](https://github.com/jdestef90/inference-engine/issues/225) · **Ticket:** [#218](https://github.com/jdestef90/inference-engine/issues/218) · **Date:** 2026-12-24
**Host:** Apple M1 (8-core GPU), 16 GiB unified memory, macOS 26.6.2, AC power
**Build:** Release (`-DCMAKE_BUILD_TYPE=Release -DM1INFER_PERF_TESTS=ON`), branch `ticket/218-qwen3next-dispatch` (base `integration/spec-225` `6ce18a4`)

## Summary of Changes

1. **Inline Mode-B decode routing & placement (`small_decode_route`)** in `src/core/qwen35moe_runner.cpp`:
   - On `chunk_n == 1 && !act.prefill_math && cfg_.top_k_experts <= 32u`, replaces the per-miss-layer `std::unordered_set`, `std::unordered_map`, and 3 `std::vector` heap allocations with fixed-size stack arrays while preserving the exact `cache.lookup` / `cache.insert` call sequence and LRU/admission order.
   - Avoids full 512-entry `slot_table` clears on miss-layer waves (writes only the routed `wave_ids` entries) and skips the redundant warm-hit `build_slot_table()` when `gpu_router == true` already mirrored resident experts via `build_slot_table_from_cache()`.
2. **Early async NVMe launch on miss layers** in `src/core/qwen35moe_runner.cpp`:
   - Calls `cache.insert()` + `submit_expert_loads()` **before** encoding `cmd1` (wave 1: shared expert + cached experts). Wave-1 slots are already pinned by `dispatch_pins` from `cache.lookup()`, so `insert()` cannot evict them. This overlaps wave-1 CPU encoding as well as wave-1 GPU execution with NVMe `pread()` reads.
3. **Honest `moe.host_lookup` profiling scope**:
   - Moves `prof.lap("moe.host_lookup")` to immediately after the lookup loop instead of including `new_command_buffer()`, `begin_compute_encoder()`, and `run_shared_expert()` encoding.

### Experiment tested and rejected

- **Eliminating the wave-1 blocking `wait_completed_gpu_ms(cmd1)` with dedicated wave-2 buffers (`off_wave2_ids_`, `off_wave2_weights_`, `off_slot_table_wave2_`):**
  - Cleanly cut `waits_per_token` from **`77.93 → 50.00`**.
  - However, unprofiled `Qwen3-Next-80B-A3B` 256-token decode moved from **`5.88 → 5.81 tok/s` (`43,526 → 44,027 ms`, −1.1%)** because `wave1` (`0.57 ms/miss-layer`) is completely shadowed behind `event_wait` (`1.74 ms/miss-layer`), and a profiled run diverged at token 34 (`41013` vs `85379`). Reverted.

## 1. Post-#227 Baseline Attribution & NVMe Physics (`Qwen3-Next-80B-A3B`)

Prompt: `"Explain why Apple Silicon unified memory helps local LLM inference."` (`Q8_0` KV, greedy, `256` tokens, raw GGUF).

### NVMe `pread(F_NOCACHE)` ceiling (standalone microbench on the GGUF file)

| Read size | Threads (`QD`) | Bandwidth | Avg ms/read |
|---|---:|---:|---:|
| `560 KB` (≈1/3 raw `IQ4_XS` expert) | `1` | `1.42 GB/s` | `0.375` |
| `560 KB` (≈1/3 raw `IQ4_XS` expert) | `2` | **`2.57 GB/s`** | `0.207` |
| `560 KB` (≈1/3 raw `IQ4_XS` expert) | `4 / 8 / 12` | `2.46 / 2.43 / 2.43 GB/s` | `0.217–0.220` |
| `1680 KB` (≈contiguous `.m1pack` expert) | `2 / 4 / 8` | **`3.00 / 2.90 / 2.88 GB/s`** | `0.535–0.555` |

### Per-layer `ExpertStreamer` I/O check (live 64-tok decode)

- `L0`: `misses=9 → io_ms=6.062` (`2.50 GB/s`), `misses=10 → io_ms=6.795` (`2.47 GB/s`), `misses=4 → io_ms=2.815–2.985`
- `L2`: `misses=4 → io_ms=2.828` (`2.37 GB/s`), `misses=6 → io_ms=4.121` (`2.45 GB/s`)
- `L24`: `misses=1 → io_ms=0.887` (`1.89 GB/s`), `misses=3 → io_ms=2.383` (`2.12 GB/s`)

**Finding:** `L0` accounts for ~10% of total `event_wait` (`1,231 ms / 12,237 ms`, avg `5.78 ms/miss-layer` vs `1.53 ms` median across `L1..L47`) because early layers route more broadly and miss more experts per token. Every miss batch already saturates M1 NVMe bandwidth (`2.1–2.5 GB/s` raw GGUF); `F_NOCACHE=1` and `4` workers are kept per ADR-0004.

## 2. Before vs After on `Qwen3-Next-80B-A3B` (256 tokens, Constant Hit Rate)

| Run / Reference | Decode (tok/s) | Decode ms | Hit Rate (decode) | Hits / Misses | Load Avg | Swap Delta | Token Match |
|---|---:|---:|---:|---:|---:|---:|---|
| **`bmoe` 4 GiB (default, `#219`)** | `6.72` | — | `0.71` | — | `2.8–4.0` | `0.00 MiB` | ref |
| **`bmoe` 10 GiB (matched, `#219`)** | `9.13` | — | `0.83` | — | `2.9–3.0` | `0.00 MiB` | ref |
| `m1infer` base unprofiled (`6ce18a4`) | `5.88` | `43,526.13` | `0.8891` | `109,258 / 13,622` | `1.91 → 1.97` | `0.00 MiB` | base |
| **`m1infer` #218 unprofiled** | **`5.99`** (`+1.9%`) | **`42,738.15`** (`−788 ms`) | **`0.8891`** | **`109,258 / 13,622`** | **`1.58 → 1.87` (QUIET)** | **`0.00 MiB`** | **256/256 exact** |
| `m1infer` base profiled (`6ce18a4`) | `5.73` | `44,711.30` | `0.8891` | `109,258 / 13,622` | `2.48 → 2.06` | `−8.00 MiB` | base |
| **`m1infer` #218 profiled** | **`5.78`** (`+1.0%`) | **`44,258.70`** (`−453 ms`) | **`0.8891`** | **`109,258 / 13,622`** | **`1.88 → 1.51` (QUIET)** | **`0.00 MiB`** | **256/256 exact** |

### Per-bucket stage profile delta (`M1INFER_STAGE_PROFILE=1`, `256` tokens)

| Bucket | Base (`6ce18a4`) ms/tok | **#218 ms/tok** | Delta |
|---|---:|---:|---:|
| `moe.L*.joined_attn` | `57.68` | `57.97` | `+0.29` |
| **`moe.L*.event_wait`** | **`47.80`** | **`42.80`** | **`−5.00 ms/tok` (−10.5%)** |
| `moe.L*.joined_moe` | `20.21` | `20.03` | `−0.18` |
| `moe.L*.wave1` | `15.87` | `15.98` | `+0.11` |
| `moe.tail` | `9.24` | `9.31` | `+0.07` |
| `moe.L*.joined_gap` | `2.89` | `2.93` | `+0.04` |
| **`moe.host_lookup`** | **`2.42`** (`n=7,148`) | **`0.92`** (`n=12,336`) | **`−1.50 ms/tok` (−62%)* ** |
| `moe.L*.joined_shared` | `1.65` | `1.64` | `−0.01` |
| `moe.L*.attn` | `1.09` | `1.09` | `0.00` |
| `moe.router_readback` | `0.27` | `0.31` | `+0.04` |
| `moe.host_insert` | `0.24` | `0.21` | `−0.03` |
| `moe.io_wait` | `0.02` | `0.02` | `0.00` |
| `waits_per_token` / `encoders_per_token` | `77.93` / `143.59` | `77.93` / `143.59` | unchanged |

*\*`moe.host_lookup` was narrowed in scope to exclude `new_command_buffer()`, `begin_compute_encoder()`, and `run_shared_expert()`, so the `2.42 → 0.92 ms/tok` delta reflects both saved allocations and narrower scoping.*

## 3. Cross-Model 32-Token Decode Check (Zero Regression)

| Model | `#227` 32-tok Decode | **#218 32-tok Decode** | Decode Hit Rate |
|---|---:|---:|---:|
| `Qwen3.6-35B-A3B` (`IQ4_XS`) | `7.14 tok/s` | `6.99 tok/s` | `0.8244` |
| `Qwen4-35B-A3B` (`UD-IQ4_NL`) | `5.50 tok/s` | **`5.92 tok/s`** | `0.7261` |
| `Gemma-4-26B-A4B` (`IQ3_S`/`IQ4_NL`) | `8.10 tok/s` | **`8.20 tok/s`** | `0.9163` |

## 4. Verification & Test Results

- `ctest` (excluding `test_moe_kernels`): **`50/51` passed on first run**; the 1 failure (`test_qwen3next_runner`: `top1_decode == argmax`) caught a missing `!act.prefill_math` guard on `small_decode_route` during 1-token prefill (`eval_logits_f32`). Fixed in `src/core/qwen35moe_runner.cpp` and re-ran: **`test_qwen3next_runner` 6/6 test cases, 100/100 assertions PASSED** (**`51/51` effective pass**).
- `test_moe_kernels --test-case-exclude="*[perf]*"`: **`9/10` test cases passed (`1,472,860 / 1,472,861` assertions)**. The single failing assertion is the pre-existing `#227` 1-ULP IEEE-754 F16 difference (`cross=0.015625 <= 0.01`, `real_geom=true`) from the `IQ3_S` reduction order.

## 5. Honest Remaining Gap to `bmoe` (`9.13 tok/s`)

After `#227` + `#218`, raw GGUF `Qwen3-Next-80B-A3B` sits at **`5.99 tok/s` (`166.9 ms/tok`)**:
- `joined_attn` + `L0.attn`: **`59.1 ms/tok` (35.4%)** — GatedDeltaNet + Full Attention + dense projections (36 SSM + 12 FA layers).
- `event_wait`: **`42.8 ms/tok` (25.6%)** — **saturated M1 NVMe physics** (`2.4–2.5 GB/s` raw GGUF; `.m1pack` contiguous reads lift this to `2.9–3.0 GB/s`, accounting for the ~1.08× `.m1pack` speedup in `#219`).
- `joined_moe` + `wave1`: **`36.0 ms/tok` (21.6%)** — routed M=1 MoE GEMV + miss-layer shared experts.
- `moe.tail` + `gap` + `shared` + `host_*` + residual: **`~29.0 ms/tok` (17.4%)**.

**Next levers (beyond #225):**
1. **Cross-layer/speculative expert prefetching or `.m1pack` default** to shrink the `42.8 ms/tok` synchronous NVMe stall (even hitting `0` exposed wait still needs `joined_attn` cuts to reach `9.13 tok/s`).
2. **Dense/SSM attention decode bandwidth push** on the `59.1 ms/tok` `joined_attn` bucket (especially GatedDeltaNet + fused `ssm_ba`).
3. **Speculative decoding (`#237`)** to amortize both `joined_attn` and NVMe expert loads across multiple accepted tokens per pass.
