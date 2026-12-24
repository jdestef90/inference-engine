# MoE M=1 Decode GEMV Isolation & Per-Layer Attribution (#226)

**Spec:** [#225](https://github.com/jdestef90/inference-engine/issues/225) · **Ticket:** [#226](https://github.com/jdestef90/inference-engine/issues/226) · **Date:** 2026-12-24
**Host:** Apple M1 (8-core GPU), 16 GiB unified memory, macOS 26.6.2, AC power
**Build:** Release (`-DCMAKE_BUILD_TYPE=Release -DM1INFER_PERF_TESTS=ON`), branch `ticket/226-moe-gemv-isolation` (base `6b4b199`)

This report replaces the earlier `#208`/`#210` prefill gather-GEMM misattribution by measuring the **actual `M=1` decode MoE GEMV kernels** (`moe_gate_up_gemv` and `moe_down_reduce_gemv` in `shaders/50_moe_gemm.metal`) in isolation and pairing them with per-layer decode attribution on `Qwen3.6-35B-A3B` and `Qwen3-Next-80B-A3B`.

## 1. Isolated M=1 MoE GEMV microbenchmark

### Method

- Added `MoEKernels::encode_moe_gemv_bench` (`src/metal/moe_kernels.mm`) with the exact same buffer bindings, `MoEParams`, grid, and threadgroup geometry as `encode_moe_forward`'s `num_tokens == 1 && !force_prefill` branch.
- Each shape verifies bit-identical output (`std::memcmp == 0`) between `encode_moe_gemv_bench` (`GateUp` + `DownReduce`) and production `encode_moe_forward` before timing.
- Weight-byte and bandwidth helpers (`gate_up_weight_bytes`, `down_weight_bytes`, `gb_per_s`) live in `tests/moe_gemm_bench_math.hpp` and are unit-tested by `tests/test_moe_gemm_bench_math.cpp`.
- Cache-busting: allocates `~192 MiB` of resident expert slots (`64–148` slots, well above M1's ~12 MiB L2/SLC) and rotates through `8` disjoint `topk_ids` buffers per timed window so weights stream from DRAM.
- Timing: median of **5** GPU-timestamped windows (`commit_and_wait_gpu_ms`), **8** dispatches per window, 2 warm-up dispatches discarded.
- Load: `2.35–2.41` (1-min load average right after build, run with `M1INFER_QUIET_LOAD_MAX=8`; labelled `PROVISIONAL` vs the `2.0` quiet ceiling).

### Command

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DM1INFER_PERF_TESTS=ON
cmake --build build --target m1infer test_moe_kernels test_moe_gemm_bench_math -j8
./build/tests/test_moe_gemm_bench_math
M1INFER_QUIET_LOAD_MAX=8 ./build/tests/test_moe_kernels --test-case="*M=1 decode GEMV isolation*"
```

### Results (GPU-timestamped medians)

| Shape (`E/top_k`, `d_model × d_ff`) | Quant (`gu` / `dn`) | `gate_up` MB | `gate_up` ms | `gate_up` GB/s | `down_reduce` MB | `down_reduce` ms | `down_reduce` GB/s | Combined ms | Combined GB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `256/8` (`2048×512`) | `IQ4_XS` / `IQ4_XS` | 8.91 | 0.470 | **18.96** | 4.46 | 0.217 | **20.54** | 0.687 | 19.46 |
| `256/8` (`2048×512`) | `IQ4_NL` / `IQ4_NL` | 9.44 | 0.412 | **22.88** | 4.72 | 0.136 | **34.60** | 0.549 | 25.79 |
| `256/8` (`2048×512`) | `IQ3_S` / `IQ3_S` | 7.21 | 0.571 | **12.63** | 3.60 | 0.204 | **17.69** | 0.774 | 13.96 |
| `256/8` (`2048×512`) | `Q8_0` / `Q8_0` | 17.83 | 0.493 | **36.19** | 8.91 | 0.161 | **55.52** | 0.653 | 40.94 |
| `512/10` (`2048×512`) | `IQ4_XS` / `IQ4_XS` | 11.14 | 0.622 | **17.90** | 5.57 | 0.277 | **20.12** | 0.899 | 18.58 |
| `512/10` (`2048×512`) | `IQ4_NL` / `IQ4_NL` | 11.80 | 0.509 | **23.18** | 5.90 | 0.177 | **33.36** | 0.686 | 25.81 |
| `512/10` (`2048×512`) | `IQ3_S` / `IQ3_S` | 9.01 | 0.726 | **12.41** | 4.51 | 0.250 | **18.02** | 0.976 | 13.84 |
| `512/10` (`2048×512`) | `Q8_0` / `Q8_0` | 22.28 | 0.554 | **40.20** | 11.14 | 0.197 | **56.46** | 0.752 | 44.47 |
| `128/8` (`2816×704`) | `IQ3_S` / `IQ4_NL` | 13.63 | 1.036 | **13.16** | 8.92 | 0.279 | **31.98** | 1.315 | 17.15 |

*(Gemma-4-26B uses `d_ff = 704`, which is not a multiple of `QK_K = 256`; its real split is `IQ3_S` `gate_up` + `IQ4_NL` `down_reduce`.)*

### Key findings from isolation

1. **`Q8_0` `down_reduce` already saturates M1 GEMV bandwidth (55.5–56.5 GB/s)**, ~81–83% of M1's 68.25 GB/s peak DRAM bandwidth. Dispatch overhead is not what limits the raw kernel.
2. **Dequantization ALU / LUT pressure dominates IQ formats:**
   - `IQ4_XS` (Qwen3.6, Qwen3-Next, Qwen4) runs at only **17.9–19.0 GB/s** (`gate_up`) and **20.1–20.5 GB/s** (`down_reduce`) — **2.7–3.1× slower** than `Q8_0` `down_reduce`.
   - `IQ4_NL` runs at **22.9–23.2 GB/s** (`gate_up`) and **32.0–34.6 GB/s** (`down_reduce`).
   - `IQ3_S` (Gemma-4-26B `gate_up`) runs at only **12.4–13.2 GB/s** (`gate_up`) and **17.7–18.0 GB/s** (`down_reduce`) — **4.2–4.5× slower** than `Q8_0` `down_reduce`.
   - Root cause in `shaders/50_moe_gemm.metal`: `moe_iq4nl_lo4`/`hi4` perform 4 scalar `constant kvalues_iq4nl_f[]` gathers per byte (256 constant-memory LUT lookups per thread per iteration in `DUAL=true`), and `moe_dot_iq3_s_sub` performs 8 `iq3s_grid[]` lookups plus 32 `select(1.0f, -1.0f, ...)` per row per iteration.
3. **`moe_gate_up_gemv` (`DUAL=true`) loses 30–35% bandwidth even on `Q8_0`:**
   - `Q8_0` `gate_up`: **36.2–40.2 GB/s** vs `Q8_0` `down_reduce`: **55.5–56.5 GB/s**.
   - `IQ4_NL` `gate_up`: **22.9–23.2 GB/s** vs `IQ4_NL` `down_reduce`: **32.0–34.6 GB/s**.
   - `IQ3_S` `gate_up`: **12.4–13.2 GB/s** vs `IQ3_S` `down_reduce`: **17.7–18.0 GB/s**.
   - In `moe_gemv_4rows_impl<true>`, a single simdgroup keeps `4 rows × 2 matrices = 8` accumulators, up to 8 `float4` `x` vectors (32 regs), and dual interleaved weight loads live inside the same K loop.

## 2. Per-layer decode attribution

Measured with `M1INFER_STAGE_PROFILE=1` (enables the `#221` joined-CB pass decomposition via `MTLFence` + `MTLComputePassDescriptor` timestamp counters), one model at a time, Q8_0 KV, greedy (`--temperature 0`), prompt `"Explain why Apple Silicon unified memory helps local LLM inference."`.

```sh
M1INFER_STAGE_PROFILE=1 ./build/src/cli/m1infer bench \
  --model <gguf> \
  --prompt "Explain why Apple Silicon unified memory helps local LLM inference." \
  --temperature 0 --max-tokens <512 for Qwen3.6 | 256 for Qwen3-Next>
```

- **Qwen3.6-35B-A3B** (41L, `256/8`, `512` tok): `8.62 tok/s` (`116.0 ms/tok`), decode hit rate **`0.9651`** (7.8 miss layers/tok), swap delta **`0.00 MiB`** (`350.06 → 350.06 MiB`), load `2.48 → 2.45`.
- **Qwen3-Next-80B-A3B** (48L, `512/10`, `256` tok): `6.54 tok/s` (`153.0 ms/tok`), decode hit rate **`0.8871`** (28.0 miss layers/tok), swap delta **`+34.50 MiB`** (`350.06 → 384.56 MiB`), load `2.33 → 3.62`.

### Wall ms/token breakdown

| Component | Qwen3.6-35B-A3B (ms/tok) | Share | Qwen3-Next-80B-A3B (ms/tok) | Share |
|---|---:|---:|---:|---:|
| **Total decode wall** | **116.0** | **100%** | **153.0** | **100%** |
| Attention / SSM (`joined_attn` + `L0.attn`) | 40.37 | 34.8% | 47.70 | 31.2% |
| Routed M=1 GEMV (`joined_moe`) | 24.71 | 21.3% | 28.75 | 18.8% |
| Miss-layer wave-1 (`wave1`: cached experts + shared) | 5.43 | 4.7% | 23.73 | 15.5% |
| Shared expert + router on hit layers (`joined_shared`) | 2.11 | 1.8% | 1.35 | 0.9% |
| Exposed expert-I/O GPU stall (`event_wait`, upper bound) | 9.97 | 8.6% | 35.70 | 23.3% |
| Last layer + LM head + top-k (`moe.tail`) | 9.69 | 8.4% | 7.00 | 4.6% |
| Joined CB internal gap (`joined_gap`) | 2.66 | 2.3% | 1.97 | 1.3% |
| Host cache/slot-table (`host_lookup`+`slot_table`+`insert`) | 0.68 | 0.6% | 1.23 | 0.8% |
| Router readback (`router_readback`) | 0.17 | 0.1% | 0.11 | 0.1% |
| CPU sync wait (`io_wait`) | 0.01 | 0.0% | 0.01 | 0.0% |
| Residual wall (CB commit/complete + inter-CB idle) | ~20.2 | 17.4% | ~5.5 | 3.6% |
| `waits_per_token` / `encoders_per_token` | `49.79` / `119.25` | — | `78.11` / `143.61` | — |

### Cross-check against isolated GEMV

- **Qwen3.6-35B-A3B (`256/8` `IQ4_XS`):** isolated `0.687 ms/layer × 40 layers = 27.5 ms/tok`. Measured `joined_moe` across 39 hit-path layers is `24.71 ms` (`0.634 ms/layer`) plus the cached-expert portion of `wave1` (`5.43 ms/tok` across 7.8 miss layers/tok) ≈ **~29 ms/tok total** — matching isolation within ~5%.
- **Qwen3-Next-80B-A3B (`512/10` `IQ4_XS`):** isolated `0.899 ms/layer × 48 layers = 43.2 ms/tok`. Measured `joined_moe` (`28.75 ms`) plus the routed-GEMV portion of `wave1` (`23.73 ms` across 28.0 miss layers/tok) ≈ **~48–50 ms/tok total** — matching isolation closely once the extra wave-1 dispatch overhead is included.

## 3. Concrete headroom targets for #227 (and what remains for #218)

### Shared M=1 MoE GEMV rewrite targets (#227)

| Kernel / Quant | Current (isolated) | Target (#227) | Per-layer saving | Per-token saving |
|---|---:|---:|---:|---:|
| `Q8_0` `gate_up` | 36.2–40.2 GB/s | **≥ 50 GB/s** | −0.10–0.13 ms | validates `DUAL` register fix |
| `IQ4_XS` (`256/8`, Qwen3.6 / Qwen4) | 19.0 / 20.5 GB/s (`0.687 ms`) | **≥ 38–45 GB/s** (`~0.30–0.35 ms`) | **−0.34–0.39 ms** | **−14–16 ms/tok** (40L) |
| `IQ4_XS` (`512/10`, Qwen3-Next) | 17.9 / 20.1 GB/s (`0.899 ms`) | **≥ 38–45 GB/s** (`~0.37–0.44 ms`) | **−0.46–0.53 ms** | **−22–25 ms/tok** (48L) |
| `IQ3_S` `gate_up` (`128/8`, Gemma-4-26B) | 13.2 GB/s (`1.036 ms`) | **≥ 30–35 GB/s** (`~0.39–0.45 ms`) | **−0.58–0.65 ms** | **−17–19 ms/tok** (30L) |
| `IQ4_NL` `down_reduce` (`128/8`, Gemma-4-26B) | 32.0 GB/s (`0.279 ms`) | **≥ 45 GB/s** (`~0.20 ms`) | **−0.08 ms** | **−2.4 ms/tok** (30L) |

### Recommended #227 engineering order

1. **Fix `IQ4_XS` / `IQ4_NL` dequant path**: replace repeated scalar `kvalues_iq4nl_f[]` constant-memory gathers with packed/in-register LUT or `half`-domain decode where parity permits.
2. **Fix `IQ3_S` dequant path**: reduce `iq3s_grid` + `select(1.0f, -1.0f, ...)` instruction count in `moe_dot_iq3_s_sub`.
3. **Fix `gate_up` (`DUAL=true`) register pressure**: test non-interleaved sequential gate-then-up or smaller `x` live range (or 2 rows/simdgroup) to recover the 30–35% gap vs `down_reduce` even on `Q8_0`.
4. **Re-check `down_reduce` `top_k` parallelism**: only after dequant ALU is fixed; `Q8_0` `down_reduce` already hits **56.5 GB/s** with the current `top_k` loop, proving DRAM bandwidth is achievable without atomic reduction overhead.

### Impact on end-to-end floors (hand-off to #218)

- **Qwen3.6-35B-A3B** (`116.0 ms/tok` / `8.62 tok/s` → floor `10.5 tok/s` = `95.2 ms/tok`): #227 alone projects **`~100–102 ms/tok` (`~9.8–10.0 tok/s`)**, nearly closing the floor. The remaining ~5–7 ms/tok sits in `joined_attn` (`40.4 ms`), CB round-trips (`~20 ms`), and `event_wait` (`10.0 ms`).
- **Qwen3-Next-80B-A3B** (`153.0 ms/tok` / `6.54 tok/s` → `bmoe` 4 GiB `6.61`, 10 GiB `9.16` = `109 ms/tok`): #227 alone projects **`~128–131 ms/tok` (`~7.6–7.8 tok/s`)**, beating default `bmoe` `6.61`. Closing the remaining ~20 ms/tok to matched-memory `bmoe` `9.16` requires reducing **`event_wait` (`35.7 ms`) + extra `wave1` dispatches** (28 miss layers/tok at hit `0.887`) and/or `joined_attn` (`47.7 ms`).
