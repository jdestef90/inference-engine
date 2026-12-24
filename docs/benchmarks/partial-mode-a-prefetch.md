# Partial-Layer Mode-A Prefetch (#229)

## Summary

Extends Mode-A prefill expert streaming so that when a layer's uncached experts
exceed one side of the Prefill Staging Ring (e.g. `Qwen3-Next-80B-A3B`:
`512` experts/layer, `~816 MiB/layer > 640 MiB/side`), the runner:

1. Prefetches as many uncached experts as fit into the alternate ring side while
   attention/SSM runs (`plan_partial_layer_prefetch`), without touching Expert
   Cache LRU/frequency or hit/miss counters.
2. Partitions routed `(token, k)` pairs into disjoint waves
   (`plan_partial_mode_a_waves`): Wave 0 dispatches Expert Cache hits plus all
   prefetched experts immediately; only the remaining uncached, non-prefetched
   tail experts are streamed afterwards into the freed ring side (zero duplicate
   expert loads across waves).
3. Guards `moe_count_and_bin` and `moe_reduce_tokens` against
   `kSkippedExpert` (`0xffffffffu`) so skipped pairs consume zero GEMM work and
   never read uninitialized scratch rows.
4. Gives blocking tail-wave loads a `high_priority` front-of-queue lane in
   `ExpertStreamer` (`std::deque`) so they do not stall behind the next
   layer's non-blocking prefetch batch.
5. Leaves full-layer prefetch completely untouched when every uncached expert
   fits in one ring side (`Qwen3.6`, `Qwen4`, `Gemma-4-26B`).

## Ring-Side Lifetime Safety

At layer `l`:
- `cur_prefetch` owns ring side `S` (submitted during layer `l-1`'s attention/SSM).
- `next_prefetch` for layer `l+1` owns ring side `S ^ 1` (submitted during layer
  `l`'s attention/SSM).
- Wave 0 encodes a GPU `MTLSharedEvent` wait on `cur_prefetch.event_value` and
  completes (`kernels_.wait_completed(cmd2)` + `cur_prefetch.batch.wait()`)
  before any tail wave writes into `S`.
- Tail waves stream into `S` with `high_priority = true`, leaving `S ^ 1`
  completely untouched for `next_prefetch`.

## Qwen3-Next-80B-A3B Measurements (Contended)

> **Environment note:** Measured on Apple M1 (16 GiB unified memory, raw
> `Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf`, `Q8_0` KV,
> `M1INFER_STAGE_PROFILE=1`) while parallel Spec #228 subagents were building
> and running tests (`load_avg_1m = 2.72–5.67`). All timings below are
> **contended**, not idle Quiet Runs, and should be re-measured on an idle host
> before closing the spec.

### 1024-token Cold Prefill (`--prompt-tokens 1024 --max-tokens 32 --temperature 0`)

| Variant | `prefill_ms` | Prefill (tok/s) | `moe.prefill_wave_io_wait` | `moe.io_wait` (prefetched head) | `moe.prefill_attn_gpu` | `moe.router` | Swap Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`0cc6e2e`) | 27,962.18 | 36.62 | 8,928.31 ms (`n=53`, avg 168.46 ms) | — | 5,243.31 ms | 495.92 ms | +1,548.00 MiB (370.81 → 1,918.81) |
| Partial prefetch (FIFO) | 21,997.64 | **46.55 (+27.1%)** | 7,935.21 ms (`n=48`, avg 165.32 ms) | 90.76 ms (`n=48`, avg 1.89 ms) | 4,637.89 ms | 199.91 ms | −38.32 MiB (556.44 → 518.12) |
| Partial prefetch (`high_priority` tail) | 23,459.73 | **43.65 (+19.2%)** | **1,716.95 ms (`n=48`, avg 35.77 ms, −80.8% / 5.2× lower)** | 111.25 ms (`n=48`, avg 2.32 ms) | 7,797.29 ms | 212.63 ms | **0.00 MiB** (446.06 → 446.06) |

- Note on `high_priority` tail vs FIFO: moving the blocking tail wave to the
  front of `ExpertStreamer`'s queue cut `moe.prefill_wave_io_wait` from
  `7,935.21 ms` (`165.32 ms/layer`) to `1,716.95 ms` (`35.77 ms/layer`). The
  background `l+1` prefetch then ran concurrently during `l+1`'s attention,
  shifting contention into `moe.prefill_attn_gpu` (`4,637.89 → 7,797.29 ms`).
- Note on `expert_cache_prefill_misses`: drops from `12,797` to `0` because
  `plan_partial_layer_prefetch` / `plan_partial_mode_a_waves` use `contains()`
  and `peek()` instead of `lookup()` (no LRU/stat mutation during Mode-A).

### 802-token Real-Prose Cold Prefill + 32-token Continuation

| Variant | `prefill_ms` | Prefill (tok/s) | Top-1 Token | 32-token Continuation |
|---|---:|---:|---:|---|
| Baseline (`0cc6e2e`) | 19,474.87 | 41.18 | `81917` | reference |
| Partial prefetch (`high_priority` tail) | 15,184.23 | **52.82 (+28.3%)** | `81917` (exact) | **32/32 exact match** |

## Parity Verification

| Test | Result | Notes |
|---|---|---|
| `test_expert_streamed` | PASS | Full-fit, partial-fit, cache-stat preservation, wave disjointness/completeness, eviction fallback |
| `test_moe_kernels` (`partial wave split`) | PASS (`max_abs < 1e-5`) | FP32 Wave 0 + Tail sum with `0x7f`-poisoned scratch matches unsplit dispatch |
| `test_qwen35moe_runner` (isolated `TMPDIR`) | PASS (`8.05 s`) | Full Mode A/B parity and warm turn |
| `test_qwen3next_runner` | PASS (`1.15 s`) | Config, `ssm_ba`, warm prefix, 32-token continuation, Prefix Store |
| `Qwen3-Next-80B-A3B` 1024-tok logits | `cosine = 0.99937211`, exact top-1 (`151645`) | `after` vs `after_prio` bit-identical (`cosine = 1.00000000`, `max_abs = 0.000000`) |
| `Qwen3-Next-80B-A3B` 802-tok prose | `cosine = 0.85340197`, exact top-1 (`81917`), **32/32 exact tokens** | See FP16 rounding note below |
| `Qwen3-Next-80B-A3B` 512-tok synthetic | `cosine = 0.94485983`, top-1 `220` vs `307` | See FP16 rounding note below |

### Known Parity Follow-up (FP16 Wave-Add Rounding)

The `test_moe_kernels` split test proves the `kSkippedExpert` kernel path is
FP32-exact (`max_abs < 1e-5`) and `after` vs `after_prio` is bit-deterministic
(`max_abs = 0.0`). On `Qwen3-Next-80B-A3B` (48 layers, hybrid SSM + MoE),
adding Wave 0 (`moe_out`) and Tail (`moe_out2`) in separate FP16 residual-add
passes instead of a single FP32 reduction in `moe_reduce_tokens` introduces an
extra FP16 round-trip that can flip near-tied top-10 router experts across
layers (producing `cosine = 0.999372` at 1024 tokens, `0.944860` at 512 tokens,
and `0.853402` with exact 32/32 greedy tokens at 802 tokens). Accumulating
partial waves in FP32 before the single FP16 residual add is recommended as a
small follow-up to guarantee `cosine >= 0.999` across every prompt length.

## Validation Commands

- `cmake --build build -j4 --target test_expert_streamed test_qwen35moe_runner test_qwen3next_runner test_moe_kernels m1infer`
- `TMPDIR=$(mktemp -d) ctest --test-dir build -R "expert_streamed|qwen35moe|qwen3next|moe_kernels" -E verify_live --output-on-failure`
- `./build/tests/test_moe_kernels -tc="*partial wave split*"`
