# Tier-2 bench suite (`bench` target, #32)

Zero-dependency stdlib Python 3 harness: `scripts/bench_suite.py`, wired to the
CMake `bench` target. It gates `m1infer` against
[`m1-16gb-baseline.json`](m1-16gb-baseline.json) and the quantitative release
gates in [`../ARCHITECTURE.md`](../ARCHITECTURE.md) §10 across the v1 models
(Qwen3.5-4B, Gemma-4-12b + MTP draft, Qwen3.6-35B-A3B, Gemma-4-26B-A4B) plus
`qwen4exp` (Qwen4-35B-A3B) on `feat/qwen4exp`.

```bash
cmake --build build --target bench            # full suite (hours on a 16 GiB M1)
python3 scripts/bench_suite.py --m1infer build/src/cli/m1infer --dry-run
python3 scripts/bench_suite.py --m1infer build/src/cli/m1infer \
    --gates parity --model Qwen3.5-4B=/path/to/model.gguf --allow-skip
python3 scripts/test_bench_suite.py            # harness-logic unit tests (standalone)
```

For per-stage GPU timing and stage dumps/diffs while investigating a gate, see
[`STAGE_DIAGNOSTICS.md`](STAGE_DIAGNOSTICS.md).

Tier split (ADR-0005/ARCHITECTURE.md §10): Tier-2 (`bench` target and this
Python suite) is **not** registered with CTest — Tier-1 `ctest` stays the
fast doctest suite. Run the harness-logic tests standalone (above); they
need no models or GPU.

## Tier-1 kernel perf assertions (`perf` label, #79)

The kernel microbenchmark doctests in `tests/test_dense_kernels.cpp` and
`tests/test_zero_copy_buffer.mm` separate correctness from hardware
thresholds:

- **Correctness** (kernel math vs a CPU/Accelerate reference, footprint
  reclamation invariants) runs in every default `ctest` invocation.
- **Performance thresholds** are tagged `[perf]` in doctest and excluded from
  the default entry (`--test-case-exclude=*[perf]*`): the GEMV decode bandwidth
  floor (>= 50 GB/s), the small-batch M=5 vs M=1 latency ratio (< 3.5x and
  below the GEMM ratio) and the zero-copy 0.00 MiB system-swap growth
  invariant.

Run them explicitly:

```bash
cmake -S . -B build-perf -DCMAKE_BUILD_TYPE=Release -DM1INFER_PERF_TESTS=ON
cmake --build build-perf -j8
ctest --test-dir build-perf -L perf --output-on-failure
```

`-DM1INFER_PERF_TESTS=ON` registers an extra `<name>_perf` CTest entry (label
`perf`) for each binary that owns `[perf]` cases; the default entries still
exclude them. A single case can also be run directly, e.g.
`./build-perf/tests/test_dense_kernels --test-case="*latency ratio*"`.

Assumed machine state: Release build, AC power, idle machine (no other
`ctest -j`, benchmark or GPU-heavy process), no thermal throttling. The
bandwidth case takes the best of three windows, but these are still hardware
measurements: treat a `perf` failure as a signal to re-measure on a quiet
machine, not as a correctness regression.

## Gates

| Gate | Checks |
| --- | --- |
| `parity` | Greedy `temp=0` top-1 + 32-token exact match, logit cosine ≥ 0.999 (Q8_0 KV) / ≥ 0.9999 (`--kv-f16`), Cold Prefills and branched Warm Prefix Turns. m1infer side: `m1infer bench --dump-logits`. Oracle: `llama-server` (`$LLAMA_SERVER_BIN`, `~/llama-nightly/llama-server`, else `PATH`) `/completions` with `logprobs`/`n_probs=vocab` for the full-vocab first-token vector (LSE-aligned with the m1infer logits before the cosine) and `n_probs=5` for the 32 token ids. MoE oracles run llama-server with `--n-cpu-moe 999`; `bmoe-server` is not driven (no full-vocab logprob dump is exposed here), so an unloadable oracle is a SKIP. |
| `performance` | ≥ 2× TTFT vs baseline branched Warm Prefix Turns (≥ 10× hybrid-SSM target reported, not the hard gate); < 5 s MoE cold loads (`bench load_ms`); ≥ 1.0× dense Cold Prefill `prompt_per_second` vs baseline; decode floors Qwen3.5-4B ≥ 16.0, Gemma-4-12b+MTP ≥ 9.6 (re-measured via `serve --draft-model` when the draft file exists), Gemma-4-26B-A4B ≥ 8.5, Qwen3.6-35B-A3B ≥ 10.5, Qwen4-35B-A3B ≥ 7.8 tok/s (0.95× the measured 8.2 baseline floor), plus ≥ 90% Expert Cache hits for MoE (`bench expert_cache_hit_rate`). Model-Swap return TTFT ≥ 2× is measured inside the memory rotation. |
| `pingpong` | Multi-Session Ping-Pong on Qwen3.5-4B / Qwen3.6-35B-A3B via `m1infer serve`: ~64K main + ~16K subagent + ~2K stray, return to main branched: > 90% reuse (`cache_n/(prompt_n+cache_n)`), < 2 s return TTFT, 0.00 MiB `vm.swapusage` delta. Token counts are overridable (`--pingpong-*-tokens`); reduced runs are smoke runs and are labeled with the counts used. |
| `memory` | Full Model-Swap rotation (every discovered model, Qwen4-35B-A3B included) through one `serve` instance with a generated `models.json` at the 13.5 GiB ceiling (`GET /status` ledger check): 0.00 MiB swap delta over the rotation and < 50 MiB `phys_footprint` (`footprint -p <serve pid>`) within 2 s of synchronous `POST /unload`. For Qwen4 the unload check also requires `ple_cache` resident bytes (and the PLE cache's Memory Ledger share) to reach 0 before the response. |

### Qwen4 Expert-Streamed gate

`qwen4exp` benchmarks the Metal Expert-Streamed runner by default;
`m1infer bench --cpu-oracle` selects the CPU tracer (the reference/parity
oracle) explicitly. The measured #88 gate numbers - parity against the tracer,
decode tok/s and the zero-swap rotation including Qwen4 - are recorded in
[`qwen4exp-gate.md`](qwen4exp-gate.md). On the current M1 the parity cosine and
the `7.8 tok/s` decode floor both fail; the rotation swap gate passes.

## SKIP / exit-code policy (explicit)

A hard gate that cannot run — missing model file, missing/unusable oracle, or
a bench mode not wired for the architecture — is reported as **SKIP with the
reason** and the process **exits non-zero**, exactly like a FAIL.
`--allow-skip` downgrades hard-gate SKIPs to warnings (exit 0 if nothing
FAILed) for subset/smoke runs; gates not selected with `--gates` are not
executed and do not affect the exit code.
`m1infer bench --warm-prefix` / `--prefix-store-flush` /
`--prefix-store-restore` are wired for all four models (dense and MoE paths
share the serve PrefixPool/PrefixStore warm APIs), and Warm Prefix parity
uses `bench --warm-prefix` internal warm-vs-cold parity chained to an
oracle cold run on the same branched prompt. The deterministic
`--prefix-store-evict-test` / `--prefix-store-64k-bench` sub-modes remain
explicitly unwired for the MoE models: the bench exits 2 with a clear
message, never a silent cold run. Results are written as JSON
(`--out`, default `./bench-results.json`).

`scripts/benchmark_baseline.py` (the legacy baseline collector) was updated
from llama-swap's `GET /unload` + `GET /running` to m1infer's synchronous
`POST /unload` + `GET /status` (`active_model`), and its process sampler now
also tracks `m1infer` serve processes (`$M1INFER_BASE_URL` overrides the
target URL).
