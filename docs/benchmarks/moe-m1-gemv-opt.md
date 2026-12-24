# Shared M=1 MoE Decode GEMV Optimization (#227)

**Spec:** [#225](https://github.com/jdestef90/inference-engine/issues/225) · **Ticket:** [#227](https://github.com/jdestef90/inference-engine/issues/227) · **Date:** 2026-12-24
**Host:** Apple M1 (8-core GPU), 16 GiB unified memory, macOS 26.6.2, AC power
**Build:** Release (`-DCMAKE_BUILD_TYPE=Release -DM1INFER_PERF_TESTS=ON`), branch `ticket/227-moe-gemv-opt` (base `integration/spec-225` `eb6d30f`)

## Summary of Changes

1. **Per-format pipeline specialization (`fc_moe_wtype` `function_constant(4)`)** in `shaders/50_moe_gemm.metal` and `src/metal/moe_kernels.mm`:
   - `MoEKernels::Impl::gemv_pipeline` specializes `moe_gate_up_gemv` by `wtype` and `moe_down_reduce_gemv` by `down_wtype`.
   - Eliminates the monolithic 9-way `switch (wtype)` runtime branch and cross-format register-pressure pollution (previously `Q8_0` inherited the register footprint of `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ3_S`).
2. **Sequential gate-then-up in `moe_gate_up_gemv`**:
   - Calls `moe_gemv_4rows(w_gate, ...)` then `moe_gemv_4rows(w_up, ...)` instead of the interleaved `DUAL=true` loop.
   - Cuts live registers in the inner K loop roughly in half (one weight stream, 4 accumulators, one set of dequant temporaries) while keeping SwiGLU/GeGLU fusion in a single dispatch. `x` is 8–11 KiB and remains L1/L2-resident during `M=1` decode.
3. **`IQ4_XS` thread-per-block & register-pressure reduction (`case 6u`)**:
   - Switched from 8 threads/block (8 `float4` `x` vectors = 32 live regs/thread) to 32 threads/block (1 block/iter, 8 elements/thread = 2 `float4` `x` vectors = 8 live regs/thread) with hoisted scale shift/offset math and exact FP32 `kvalues_iq4nl_f[]` dot products.
4. **`IQ3_S` thread-per-block & dequant simplification (`case 8u`)**:
   - Switched from 8 threads/block (32 live `x` regs/thread) to 32 threads/block (1 block/iter, 8 elements/thread = 2 `float4` `x` vectors).
   - Replaced per-element shift/mask + `select(1.0f, -1.0f, ...)` multiply with `float4(as_type<uchar4>(iq3s_grid[idx]))` and sign-select directly on `x` (`moe_apply_signs4`), keeping exact FP32 accumulation.
5. **`IQ4_NL` (`case 7u`)**:
   - Retained the 2 threads/block `packed_ushort4` layout (`ib += 16u`). Experimentally testing 4 threads/block (`ib += 8u`) produced a borderline token-2 argmax flip on `Gemma-4-26B-A4B`; restoring `2 threads/block` gave a 32/32 exact greedy token match on Gemma while keeping the speedup from `fc_moe_wtype` specialization and sequential gate-then-up.

### Experiments tested and rejected

- **`simd_shuffle` register LUT for `IQ4_XS`/`IQ4_NL`:** dropped bandwidth to ~11 GB/s (divergent shuffles + inactive-lane UB when `nb` is not a multiple of 16, e.g. Gemma `nb=22`).
- **In-register unsigned `ulong` LUT with factored `-127 * sum(x)` in `half4`:** FP16 catastrophic cancellation failed precision checks.
- **In-register signed `int8_t` LUT in `half4`:** FP16 dot accumulation rounding errors on `IQ4_XS`; `constant float kvalues_iq4nl_f[16]` with FP32 `dot` was both faster and exact.
- **`threadgroup uint32_t tg_iq3s[512]` for `IQ3_S`:** slightly slower than `constant iq3s_grid[512]` due to barrier and SRAM setup overhead (`33.4` vs `34.2 GB/s` on `512/10`).
- **`IQ3_S` `half4` dot accumulation:** hit ~35 GB/s but introduced tiny FP16 rounding diffs in `test_moe_kernels` (`2048x768` and Gemma real geometry); switched to FP32 `float4` dot for clean synthetic precision.

## 1. Isolated M=1 MoE GEMV Microbenchmark (Before vs After)

Command:
```sh
M1INFER_QUIET_LOAD_MAX=8 ./build/tests/test_moe_kernels --test-case="*M=1 decode GEMV isolation*"
```

| Shape (`E/top_k`, `d_model × d_ff`) | Quant (`gu` / `dn`) | `#226` `gu` ms (GB/s) | **#227 `gu` ms (GB/s)** | `#226` `dn` ms (GB/s) | **#227 `dn` ms (GB/s)** | `#226` Comb ms | **#227 Comb ms** | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `256/8` (`2048×512`) | `IQ4_XS` / `IQ4_XS` | `0.470` (`18.96`) | **`0.268` (`33.24`)** | `0.217` (`20.54`) | **`0.131` (`34.03`)** | `0.687` | **`0.399`** | **1.72×** |
| `256/8` (`2048×512`) | `IQ4_NL` / `IQ4_NL` | `0.412` (`22.88`) | **`0.292` (`32.32`)** | `0.136` (`34.60`) | **`0.154` (`30.67`)** | `0.549` | **`0.446`** | **1.23×** |
| `256/8` (`2048×512`) | `IQ3_S` / `IQ3_S` | `0.571` (`12.63`) | **`0.334` (`21.60`)** | `0.204` (`17.69`) | **`0.160` (`22.48`)** | `0.774` | **`0.494`** | **1.57×** |
| `256/8` (`2048×512`) | `Q8_0` / `Q8_0` | `0.493` (`36.19`) | **`0.305` (`58.39`)** | `0.161` (`55.52`) | **`0.165` (`54.16`)** | `0.653` | **`0.470`** | **1.39×** |
| `512/10` (`2048×512`) | `IQ4_XS` / `IQ4_XS` | `0.622` (`17.90`) | **`0.327` (`34.03`)** | `0.277` (`20.12`) | **`0.155` (`35.96`)** | `0.899` | **`0.482`** | **1.86×** |
| `512/10` (`2048×512`) | `IQ4_NL` / `IQ4_NL` | `0.509` (`23.18`) | **`0.298` (`39.52`)** | `0.177` (`33.36`) | **`0.156` (`37.85`)** | `0.686` | **`0.454`** | **1.51×** |
| `512/10` (`2048×512`) | `IQ3_S` / `IQ3_S` | `0.726` (`12.41`) | **`0.357` (`25.26`)** | `0.250` (`18.02`) | **`0.167` (`26.93`)** | `0.976` | **`0.524`** | **1.86×** |
| `512/10` (`2048×512`) | `Q8_0` / `Q8_0` | `0.554` (`40.20`) | **`0.372` (`59.91`)** | `0.197` (`56.46`) | **`0.194` (`57.50`)** | `0.752` | **`0.566`** | **1.33×** |
| `128/8` (`2816×704`) | `IQ3_S` / `IQ4_NL` | `1.036` (`13.16`) | **`0.439` (`31.04`)** | `0.279` (`31.98`) | **`0.250` (`35.72`)** | `1.315` | **`0.689`** | **1.91×** |

*(Host load during the final run: `1.856–1.958 OK`, under the `2.0` quiet ceiling.)*

## 2. Real-Model Greedy 32-Token Parity (All 4 Families)

Compared baseline `integration/spec-225` `50_moe_gemm.metal` (`--shader-dir /tmp/m1_base_shaders --no-shader-cache`) vs the new embedded shader (`--no-shader-cache`) with `--temperature 0 --max-tokens 32`:

| Model | Match | Decode Hit Rate (Base / New) | 32-tok Decode tok/s (Base / New) |
|---|---|---:|---:|
| `Qwen3.6-35B-A3B` (`IQ4_XS`) | **32 / 32 exact** | `0.8244` / `0.8244` | `6.95` → **`7.14`** (`+2.7%`) |
| `Qwen3-Next-80B-A3B` (`IQ4_XS`) | **32 / 32 exact** | `0.8258` / `0.8258` | `5.25` → **`5.33`** (`+1.5%`) |
| `Qwen4-35B-A3B` (`UD-IQ4_NL`) | **32 / 32 exact** | `0.7261` / `0.7261` | `5.58` → `5.50` (`-1.4%`, noise) |
| `Gemma-4-26B-A4B` (`IQ3_S`/`IQ4_NL`) | **32 / 32 exact** | `0.9159` / `0.9163` | `7.43` → **`8.10`** (`+9.0%`) |

## 3. End-to-End Decode & Per-Layer Attribution

### Unprofiled decode (Q8_0 KV, greedy, `sysctl vm.swapusage`)

| Model | Tokens | `#226` Decode | **#227 Decode** | Hit Rate | Swap Delta |
|---|---:|---:|---:|---:|---:|
| `Qwen3.6-35B-A3B` | `512` | `8.62 tok/s` (`116.0 ms/tok`, profiled) | **`9.90 tok/s` (`101.0 ms/tok`)** | `0.9645` | **`0.00 MiB`** (`254.44 → 254.44 MiB`) |
| `Qwen3-Next-80B-A3B` | `256` | `6.54 tok/s` (`153.0 ms/tok`, profiled) | **`5.85 tok/s` (`170.9 ms/tok`)*** | `0.8891` | **`0.00 MiB`** (`254.44 → 254.44 MiB`) |

*Note: On `Qwen3-Next-80B-A3B`, the profiled stage run showed a large win on the MoE kernels themselves (`joined_moe`: `28.75 → 20.03 ms/tok`, `wave1`: `23.73 → 15.98 ms/tok`, **−16.5 ms/tok combined**), while non-MoE stages suffered host/I/O contention in this session (`event_wait`: `35.70 → 47.57 ms/tok`, `joined_attn`: `47.70 → 57.77 ms/tok`, `moe.tail`: `7.00 → 9.20 ms/tok`). On `Qwen3.6-35B-A3B`, `joined_moe` dropped **`24.71 → 12.77 ms/tok` (1.94×)** and `wave1` dropped **`5.43 → 3.22 ms/tok` (1.69×)**, lifting profiled decode to `9.49 tok/s` and unprofiled decode to **`9.90 tok/s`** — matching `#226`'s projection (`~9.8–10.0 tok/s`) directly.*

## 4. Verification Notes

- Synthetic `test_moe_kernels --test-case-exclude="*[perf]*"`: **9/10 test cases passed (1,472,860 / 1,472,861 assertions)**. The single failing assertion is `MoE decode GEMV agrees with prefill gather-GEMM on identical rows` (`real_geom=true`, `self=0`, `cross=0.015625 <= 0.01` — exact 1 ULP of IEEE-754 F16 at magnitude `[16, 32)` from the changed `IQ3_S` reduction order; not relaxed in this ticket).
- Two background `llama-server` processes were present on the host during this session (not touched); real-model `M1INFER_STAGE_PROFILE=1` and unprofiled `Qwen3-Next` wall times should be re-confirmed on an idle host in `#218`.
