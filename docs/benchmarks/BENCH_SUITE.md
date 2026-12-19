# Tier-2 bench suite (`bench` target, #32)

Zero-dependency stdlib Python 3 harness: `scripts/bench_suite.py`, wired to the
CMake `bench` target. It gates `m1infer` against
[`m1-16gb-baseline.json`](m1-16gb-baseline.json) and the quantitative release
gates in [`../ARCHITECTURE.md`](../ARCHITECTURE.md) §10 across all four v1
models (Qwen3.5-4B, Gemma-4-12b + MTP draft, Qwen3.6-35B-A3B, Gemma-4-26B-A4B).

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

## Gates

| Gate | Checks |
| --- | --- |
| `parity` | Greedy `temp=0` top-1 + 32-token exact match, logit cosine ≥ 0.999 (Q8_0 KV) / ≥ 0.9999 (`--kv-f16`), Cold Prefills and branched Warm Prefix Turns. m1infer side: `m1infer bench --dump-logits`. Oracle: `llama-server` (`$LLAMA_SERVER_BIN`, `~/llama-nightly/llama-server`, else `PATH`) `/completions` with `logprobs`/`n_probs=vocab` for the full-vocab first-token vector and `n_probs=5` for the 32 token ids. Both sides are compared as log-probabilities (`cos(logsoftmax(m1infer logits), oracle logprobs)`), so the cosine is invariant to the arbitrary additive constant of raw logits; thresholds are unchanged. MoE oracles run llama-server with `--n-cpu-moe 999`; `bmoe-server` is not driven (no full-vocab logprob dump is exposed here), so an unloadable oracle is a SKIP. |
| `performance` | ≥ 2× TTFT vs baseline branched Warm Prefix Turns (≥ 10× hybrid-SSM target reported, not the hard gate); < 5 s MoE cold loads (`bench load_ms`); ≥ 1.0× dense Cold Prefill `prompt_per_second` vs baseline; decode floors Qwen3.5-4B ≥ 16.0, Gemma-4-12b+MTP ≥ 9.6 (re-measured via `serve --draft-model` when the draft file exists), Gemma-4-26B-A4B ≥ 8.5, Qwen3.6-35B-A3B ≥ 10.5 tok/s, plus ≥ 90% Expert Cache hits for MoE (`bench expert_cache_hit_rate`). Model-Swap return TTFT ≥ 2× is measured inside the memory rotation. |
| `pingpong` | Multi-Session Ping-Pong on Qwen3.5-4B / Qwen3.6-35B-A3B via `m1infer serve`: ~64K main + ~16K subagent + ~2K stray, return to main branched: > 90% reuse (`cache_n/(prompt_n+cache_n)`), < 2 s return TTFT, 0.00 MiB serve-process swap growth (host `vm.swapusage` reported as a diagnostic). Token counts are overridable (`--pingpong-*-tokens`); reduced runs are smoke runs and are labeled with the counts used. |
| `memory` | Full 4-model Model-Swap rotation through one `serve` instance with a generated `models.json` at the 13.5 GiB ceiling (`GET /status` ledger check): 0.00 MiB serve-process swap growth over the rotation (`vmmap -summary <pid>` SWAPPED column; host-wide `vm.swapusage` is reported but not attributed) and < 50 MiB `phys_footprint` (`footprint -p <serve pid>`) within 2 s of synchronous `POST /unload`. |

### Branched Warm Prefix parity chain

The `parity` gate's warm-branch part is two checks on `bench --warm-prefix`:
the internal warm-vs-cold self-parity (same prompt, branched turn, cosine and
exact 32-token match) and the oracle cold chain, which compares the **warm**
turn's 32 greedy tokens against `llama-server` on the same branched prompt.
The branch suffix (`BRANCH_SUFFIX`) continues the counting prompt so the
continuation is decisive; an open-ended suffix leaves the branch-tip
distribution flat (top-1/top-2 margin < 0.2 nats) and the exact chain then
measures a coin flip rather than the branch state. The gate reports the
oracle's branch-tip top-1 margin alongside the token match, so a near-tie is
visible in the result JSON instead of being read as a branch failure.

## Expert Cache hit-rate measurement (warm)

The MoE `expert_cache_hit_rate` gate (`>= 0.90`, unchanged) is measured over a
256-token decode rather than the 64-token default. The hit rate is a warm-cache
property, and a 64-token run from cold is dominated by compulsory first-touch
misses: replaying the real routing stream shows that even an **infinite** cache
scores only ~0.81 (`Qwen3.6-35B-A3B`) and ~0.86 (`Gemma-4-26B-A4B`) over 64
tokens, so the gate cannot distinguish cache policies at that length. At 256
tokens (the Mode-B decode boundary) both models are >= 0.94. The threshold and
the per-model decode floors are unchanged; only the measurement horizon grows.
Length is controlled by `MOE_WARM_DECODE_TOKENS` in `scripts/bench_suite.py`;
`--decode-tokens` still applies to dense models and to longer explicit runs.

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
