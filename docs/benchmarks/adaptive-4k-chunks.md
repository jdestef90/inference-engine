# Adaptive 4,096-Token Prefill Chunks (ADR-0011, Ticket #230)

## Summary

Implements ADR-0011: default prefill chunk sizing splits by **Residency Mode**:

- **Expert-Streamed** models (`qwen35moe`, `qwen3next`, `gemma4moe`, `qwen4exp`) default to **`4,096`**-token chunks when the **Memory Ledger** has headroom for the larger activation scratch, falling back to `2,048` on `std::bad_alloc`.
- **RAM-Resident** models (`qwen35`, `gemma4`) keep the **`2,048`**-token default.
- Explicit `--chunk-size` overrides in `m1infer bench` and `set_prefill_chunk_tokens()` calls in the server/engine API continue to override the Residency Mode default.
- `ModelCoordinator` steps down along **`4,096 -> 2,048 -> 1,024 -> 512`** under macOS memory pressure before rejecting new turns with `503` (rung `6` for `4,096`-base models; rung `5` for `2,048`-base models). `Normal` restores the loaded model's base chunk (`4,096` or `2,048`).
- Abort-boundary **Prefix Checkpoint** preservation continues to run at every chunk boundary.

## Verification

- Built cleanly (`cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4`).
- Full `ctest` suite: **47/48** passed in the initial shared-`/tmp` run; `test_qwen35moe_runner` failed with a temp-file race against a concurrent sibling subagent on `/var/folders/.../T/m1infer_synth_qwen35moe_tiny.gguf`.
- Re-running `test_qwen35moe_runner` with an isolated `TMPDIR` passed (**1/1**).
- Effective result: **48/48** passing.

## Live 4K-Prompt Benchmark (Deferred / Host Contention)

A live `4K`-prompt Quiet Run on `Qwen3-Next-80B-A3B` and `Gemma-4-26B-A4B` was **not** executed in this subagent run because the host was actively contended by parallel Spec #228 subagents (concurrent `m1infer bench` on `Qwen3-Next-80B-A3B` and `clang++` Release builds from Ticket #231). Per the Quiet Protocol, a final idle-host Quiet Run comparing `4,096` vs `2,048` default chunks with `0.00 MiB` swap growth and unchanged numerical parity should be executed once the integration branch is quiet.
