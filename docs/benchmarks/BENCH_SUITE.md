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
python3 scripts/bench_suite.py --m1infer build/src/cli/m1infer \
    --gates performance --tier long --models Qwen3.5-4B   # opt-in long workload
build/src/cli/m1infer bench --model /path/to/model.gguf --tier long
# Quiet cold-prefill measurement (median of 3, with quiet-check signals):
python3 scripts/bench_suite.py --m1infer build/src/cli/m1infer \
    --gates performance --models Qwen3.5-4B --quiet-check \
    --model Qwen3.5-4B=/path/to/model.gguf
python3 scripts/test_bench_suite.py            # harness-logic unit tests (standalone)
```

For per-stage GPU timing and stage dumps/diffs while investigating a gate, see
[`STAGE_DIAGNOSTICS.md`](STAGE_DIAGNOSTICS.md).

Tier split (ADR-0005/ARCHITECTURE.md §10): Tier-2 (`bench` target and this
Python suite) is **not** registered with CTest — Tier-1 `ctest` stays the
fast doctest suite. Run the harness-logic tests standalone (above); they
need no models or GPU.

## Workload tiers

Generated-token budgets for decode measurements (`--tier` on both
`scripts/bench_suite.py` and `m1infer bench`). Prompt length is independent
and unchanged: the suite keeps its 1024-token cold prompt and 4096-token warm
prefix, so a tier never conflates prompt and generated length.

| Tier | Generated tokens | Use |
| --- | --- | --- |
| `short` | 256 | Opt-in shorter run |
| `medium` | 1024 | Gating default |
| `long` | 4096 | Opt-in long run |

`--decode-tokens N` overrides `--tier`. The spec text once called the gate
default “medium (256)”; the settled decision is the medium tier, i.e. 1024
generated tokens, and `--tier short` unambiguously means 256.

`scripts/bench_suite.py` `WORKLOAD_TIERS` is the single authority for these
values; the C++ `--tier` chain in `src/cli/main.cpp`, `workload_tiers.tiers` in
the baseline JSON, this table and `GLOSSARY.md` mirror it. Unit tests parse the
C++ chain and the baseline JSON and fail if either drifts.

On the CLI, `--tier` only sets the generated-token budget of the plain
decode/throughput path. Parity (`--dump-logits`/`--verify-parity`),
prefix-store, evict/64k and sub-agent modes have fixed semantics, so they keep
their own `--max-tokens` (an explicit `--max-tokens` always wins).

Which tier each gate uses:

| Gate | Generated length |
| --- | --- |
| `parity` | Fixed 32 tokens (exact-match budget; not tiered) |
| `performance` decode | Workload tier (default medium = 1024); the cold-prefill run uses a fixed 8-token decode |
| `performance` warm TTFT | Fixed 16-token turns (TTFT, not decode throughput) |
| `pingpong` | Fixed 8-token turns |
| `memory` | Fixed 4–8-token turns |

Per-tier wall-clock cost (planning estimates; decode time is linear in
generated tokens). qwen4exp streams its PLE table from NVMe at ~2.5 tok/s, so
the long tier is ~27 minutes *per qwen4 decode run*:

| Tier | Qwen3.5-4B @16 | Gemma-4-12b @9.6 | Qwen3.6-35B-A3B @10.5 | Gemma-4-26B-A4B @8.5 | Qwen4-35B-A3B @2.5 |
| --- | --- | --- | --- | --- | --- |
| short (256) | 16 s | 27 s | 24 s | 30 s | 1.7 min |
| medium (1024) | 64 s | 1.8 min | 1.6 min | 2.0 min | 6.8 min |
| long (4096) | 4.3 min | 7.1 min | 6.5 min | 8.0 min | 27.3 min |

The suite prints this table before running (and under `--dry-run`) and records
the actual `workload_tier`, `generated_tokens` and `decode_wall_s` for each
decode result. Tier-keyed baselines live under `workload_tiers` in
[`m1-16gb-baseline.json`](m1-16gb-baseline.json); the existing model/swap
sections are unchanged. The decode floors were set from 64-token runs, so at
any other generated length the decode floor comparison is **reported**
(`REPORT`, labelled “re-baseline required”), not gated, until the measurement
phase records new values. It is a hard gate again only when run at exactly 64
generated tokens (`--decode-tokens 64`). This is recorded in
`workload_tiers.gate_impact` in the baseline JSON.

## Quiet-machine measurement protocol (#94)

The numbers this suite records assume a **quiet machine**:

- Machine idle: no other builds, tests, browsers, indexers or ML jobs.
- On AC power (not battery), lid open, no low-power mode.
- No parallel `cmake --build` or test runs while measuring.
- Thermals settled: let the machine rest a few minutes after a build or a
  model load before measuring.
- No other model loaded (unload any `m1infer serve` instance first).

`--quiet-check` records the three signals around every repetition of the
measured cold-prefill turn: the **1-minute load average**, the
**`vm.swapusage` delta** across the run, and the **thermal/power state** from
`pmset -g therm` (CPU speed/scheduler limits, available CPUs, power status;
keys the machine does not report are omitted). The cold-prefill turn is run N
times (`--repetitions`, default 3) and the gate uses the **median**, but **all
samples** (and min/max) are written to the results JSON under
`measured.cold_prefill_samples`, with the raw per-run signals under
`measured.quiet_samples`. Both are attached to every gate result derived from
that measurement (MoE cold-load and decode included), not just the dense
cold-prefill gate.

Contention is detected when the 1-minute load average exceeds
`--quiet-load-max` (default 2.0), `vm.swapusage` grows by more than
`--quiet-swap-max-mib` (default 0), or `pmset` reports a CPU speed/scheduler
limit below 100. A contended run is **labelled `CONTENDED`** in the gate detail
and in the results JSON (`measured.contended`, top-level `quiet_contended`); it
is **not failed** and does not silently become a baseline. `--quiet-abort` is
the explicit hard-abort flag: the first contended sample stops the run and the
gate FAILs. It implies `--quiet-check`, so it is never silently inert.

### Recorded quiet cold-prefill numbers

Measured 2026-12-20 on an M1 16 GiB (AC power, 1-minute load ~1.0-1.5). Each
cell is the median of 3 cold-prefill turns (1024-token prompt) in
`prompt_per_second`; every sample, plus the quiet signals, is recorded in
[`m1-16gb-baseline.json`](m1-16gb-baseline.json) under
`workload_tiers.cold_prefill_tps`.

| Model | short | medium | long |
|---|---:|---:|---:|
| Qwen3.5-4B | 133.7 | 133.7 | 133.4 |
| Gemma-4-12b | 46.8 *(CONTENDED)* | 46.6 *(CONTENDED)* | 46.5 *(CONTENDED)* |
| Qwen3.6-35B-A3B | 124.3 | 124.1 | 123.9 |
| Gemma-4-26B-A4B | 77.3 *(CONTENDED)* | 77.3 | 77.3 |
| Qwen4-35B-A3B | 4.47 *(CONTENDED)* | 4.47 *(CONTENDED)* | 4.47 *(CONTENDED)* |

`CONTENDED` rows had swap growth (Gemma-4-12b) or load above 2.0 on a sample
(Gemma-4-26B-A4B short, Qwen4-35B-A3B); they are marked, not failed, and should
be re-measured before being treated as a baseline. Qwen4-35B-A3B no longer
times out after the qwen4exp Metal runner was merged: its cold prefill is
4.47 tok/s median with samples 4.45/4.47/4.47. Cold prefill is tier-independent,
so the same 3-sample batch is recorded under every tier.

Tiered decode medians (single decode run per model/tier) are in
`workload_tiers.models_decode_tps`; as the tiers get longer the rate drops
(e.g. Qwen3.5-4B 13.9 -> 11.9 -> 7.6 tok/s, Qwen4-35B-A3B 2.93 -> 2.79 -> 2.35),
which is exactly why the short-only benchmark flattered decode throughput.

`[perf]` opt-in gating (#79): hardware-threshold doctest cases are tagged
`[perf]` and excluded from the default CTest entries; they only run when
configured with `-DM1INFER_PERF_TESTS=ON` (label `perf`). The quiet protocol is
a Tier-2 (`bench` target) concern and is not registered with CTest, so a
contended run can never turn `ctest` red. Treat a `[perf]` failure as
"re-measure on a quiet machine", not a correctness regression.

## Tier-1 kernel perf assertions (`perf` label, #79)

The kernel microbenchmark doctests in `tests/test_dense_kernels.cpp` and
`tests/test_zero_copy_buffer.mm` separate correctness from hardware
thresholds:

- **Correctness** (kernel math vs a CPU/Accelerate reference, footprint
  reclamation invariants) runs in every default `ctest` invocation.
- **Performance thresholds** are tagged `[perf]` in doctest and excluded from
  the default entry (`--test-case-exclude=*[perf]*`): the GEMV decode bandwidth
  floor (>= 50 GB/s), the small-batch M=5 batch-vs-GEMM cliff guard (M=5 batch
  GPU time < 0.8x the tiled GEMM at the same shape, for Q4_K/Q5_K/Q6_K/Q8_0/
  IQ4_XS; the old M=5/M=1 ratio was retired in #164 because M=1 speedups raise
  it even when M=5 improves) and the zero-copy 0.00 MiB system-swap growth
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
`./build-perf/tests/test_dense_kernels --test-case="*GEMM cliff*"`.

Assumed machine state: Release build, AC power, idle machine (no other
`ctest -j`, benchmark or GPU-heavy process), no thermal throttling. The
bandwidth case takes the best of three windows, but these are still hardware
measurements: treat a `perf` failure as a signal to re-measure on a quiet
machine, not as a correctness regression.

## Gates

| Gate | Checks |
| --- | --- |
| `parity` | Greedy `temp=0` top-1 + 32-token exact match, logit cosine ≥ 0.999 (Q8_0 KV) / ≥ 0.9999 (`--kv-f16`), Cold Prefills and branched Warm Prefix Turns. m1infer side: `m1infer bench --dump-logits`. Oracle: `llama-server` (`$LLAMA_SERVER_BIN`, `~/llama-nightly/llama-server`, else `PATH`) `/completions` with `logprobs`/`n_probs=vocab` for the full-vocab first-token vector and `n_probs=5` for the 32 token ids. Both sides are compared as log-probabilities (`cos(logsoftmax(m1infer logits), oracle logprobs)`), so the cosine is invariant to the arbitrary additive constant of raw logits; thresholds are unchanged. MoE oracles run llama-server with `--n-cpu-moe 999`; `bmoe-server` is not driven (no full-vocab logprob dump is exposed here), so an unloadable oracle is a SKIP. |
| `performance` | ≥ 2× TTFT vs baseline branched Warm Prefix Turns (≥ 10× hybrid-SSM target reported, not the hard gate); < 5 s MoE cold loads (`bench load_ms`); ≥ 1.0× dense Cold Prefill `prompt_per_second` vs baseline; decode floors Qwen3.5-4B ≥ 16.0, Gemma-4-12b+MTP ≥ 9.6 (re-measured via `serve --draft-model` when the draft file exists), Gemma-4-26B-A4B ≥ 8.5, Qwen3.6-35B-A3B ≥ 10.5, Qwen4-35B-A3B ≥ 7.8 tok/s (0.95× the measured 8.2 baseline floor), plus ≥ 90% Expert Cache hits for MoE (`bench expert_cache_hit_rate`). Model-Swap return TTFT ≥ 2× is measured inside the memory rotation. |
| `pingpong` | Multi-Session Ping-Pong on Qwen3.5-4B / Qwen3.6-35B-A3B via `m1infer serve`: ~64K main + ~16K subagent + ~2K stray, return to main branched: > 90% reuse (`cache_n/(prompt_n+cache_n)`), < 2 s return TTFT, 0.00 MiB serve-process swap growth (host `vm.swapusage` reported as a diagnostic). Token counts are overridable (`--pingpong-*-tokens`); reduced runs are smoke runs and are labeled with the counts used. |
| `memory` | Full Model-Swap rotation (every discovered model, Qwen4-35B-A3B included) through one `serve` instance with a generated `models.json` at the 13.5 GiB ceiling (`GET /status` ledger check): 0.00 MiB serve-process swap growth over the rotation (`vmmap -summary <pid>` SWAPPED column; host-wide `vm.swapusage` is reported but not attributed) and < 50 MiB `phys_footprint` (`footprint -p <serve pid>`) within 2 s of synchronous `POST /unload`. For Qwen4 the unload check also requires `ple_cache` resident bytes (and the PLE cache's Memory Ledger share) to reach 0 before the response. |
| `subagent` | **Reported metric, not a gate yet** (opt-in via `--gates subagent`; not in the default set). Sub-agent handoff (#95) on the qwen35 dense bench path and on `qwen4exp` (Qwen4-35B-A3B, runner-owned Prefix State): ~8K main prefix spilled to the Prefix Store, one sub-agent turn on a separate prompt (cold prefill + short decode), main prefix restored, one warm main turn. Reports whether the restored turn's evaluated token count is the suffix + new turn (`main_after_prompt_n <= suffix_n + 2`, `main_after_cache_n >= main_prefix_n`), main TTFT before/after, `prefix_spill_ms`/`prefix_restore_ms`, spill/restore bytes, and the `vm.swapusage` delta. It never FAILs; the would-be gate decision is recorded as `would_gate_pass` and it is promoted to a hard gate only after two stable baseline runs. The remaining MoE / gemma4 bench paths are explicitly unwired and reported with the reason (documented limitation). |

### MoE oracle attribution

The MoE parity oracle runs `llama-server` with `--n-cpu-moe 999`, which moves
only the routed-expert tensors to the CPU backend (routing and the shared
expert stay on the GPU). That is a different arithmetic path from m1infer's
GPU gather-GEMM, so a MoE residual is not an engine verdict by itself.
[`MOE_ORACLE_ATTRIBUTION.md`](MOE_ORACLE_ATTRIBUTION.md) documents the
CPU-oracle / GPU-oracle / m1-tracer comparison and its classification
criteria; `scripts/moe_oracle_attribution.py plan|compare` produces and
classifies the artifacts (its unit tests run standalone:
`python3 scripts/test_moe_oracle_attribution.py`). No gate threshold changes.

### Qwen4 Expert-Streamed gate

`qwen4exp` benchmarks the Metal Expert-Streamed runner by default;
`m1infer bench --cpu-oracle` selects the CPU tracer (the reference/parity
oracle) explicitly. The measured #88 gate numbers - parity against the tracer,
decode tok/s and the zero-swap rotation including Qwen4 - are recorded in
[`qwen4exp-gate.md`](qwen4exp-gate.md). On the current M1 the parity cosine and
the `7.8 tok/s` decode floor both fail; the rotation swap gate passes.

### Branched Warm Prefix parity chain

The `parity` gate's warm-branch part is the internal warm-vs-cold self-parity
from `bench --warm-prefix` (same prompt, branched turn, cosine >= 0.999 and
exact 32-token match), plus an oracle cold chain reported alongside it. The
branch suffix (`BRANCH_SUFFIX`) continues the counting prompt so the
continuation is decisive; an open-ended suffix leaves the branch-tip
distribution flat (top-1/top-2 margin < 0.2 nats) and the exact chain then
measures a coin flip rather than the branch state.

Three details keep the check honest (#56):

- **The cold reference keeps the warm turn's chunk segmentation.** It
  prefills the shared prefix in one call, then evaluates the suffix from
  `cache_n`, instead of one single-call prefill. Chunked prefill is not
  bitwise length-invariant: measured on Qwen3.6-35B-A3B, the same prompt
  scores cosine 0.9974 between one 31-token chunk and a 23+8 split, and the
  warm turn was bit-identical to the 23+8 cold run. A single-call reference
  therefore measured the chunker, not prefix reuse.
- **The oracle chain is a diagnostic, not the branch verdict.** The oracle
  cold run carries no branch state, so when warm equals cold exactly a chain
  mismatch cannot be attributed to the branch. The chain compares the branch
  continuation (`warm_branch_token_ids`, printed under its own key - the dense
  paths used to print only turn 1 under `generated_token_ids`) against
  `llama-server` on the same branched prompt. An oracle response shorter than
  32 tokens is reported as **inconclusive**, never as a 0/32 mismatch, and the
  chain is skipped for the Qwen3.5 warm scenario because it builds a synthetic
  system prefix rather than continuing the CLI prompt. The oracle's
  branch-tip top-1 margin is recorded so a near-tie stays visible in the
  result JSON.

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
share the serve PrefixPool/PrefixStore warm APIs) and for `qwen4exp`
(Qwen4-35B-A3B) through its runner-owned `Qwen4ExpPrefixPool` - the same
Prefix State path serve uses, with Q8_0 KV Pages (so `--kv-f16` is rejected
for these modes). Warm Prefix parity gates on `bench --warm-prefix` internal
warm-vs-cold parity, with the oracle cold run on the same branched prompt
reported as a diagnostic. The deterministic `--prefix-store-evict-test` /
`--prefix-store-64k-bench` sub-modes remain explicitly unwired for the MoE
models and for `qwen4exp`: the bench exits 2 with a clear message, never a
silent cold run. Results are written as JSON (`--out`, default
`./bench-results.json`).

## Sub-agent Handoff scenario (#95)

The sub-agent workflow benchmark keeps the main agent's long context out of the
way while a sub-agent runs, then brings it back as a Warm Prefix Turn instead of
re-prefilling it. It runs sequentially on one model through the qwen35 dense
bench path or the qwen4exp (Qwen4-35B-A3B) Prefix State path:

1. Build a main prefix (~8K tokens, `--subagent-main-tokens`) and record a
   normal Warm Prefix Turn TTFT.
2. Spill the main prefix to the Prefix Store (`flush_to_prefix_store`).
3. Run one sub-agent turn on a separate prompt (`--subagent-sub-tokens`, cold
   prefill + short decode).
4. Restore the main prefix (`try_restore_from_prefix_store`).
5. Run one warm main-agent turn.

The restored turn should evaluate only the suffix plus the new turn, never the
whole prefix: the reported criteria are `restored=1`,
`main_after_cache_n >= main_prefix_n`, and
`main_after_prompt_n <= suffix_n + 2`. It also reports spill and restore time
and bytes and the `vm.swapusage` delta. Main TTFT before vs after is recorded
too.

This scenario is a **reported metric, not a gate yet**: it is opt-in
(`--gates subagent`), its result status is `REPORT` and it never FAILs the run.
The would-be decision is recorded as `would_gate_pass`; it is promoted to a
hard gate only after two stable baseline runs. That is why it is absent from
the default `--gates` set.

```bash
python3 scripts/bench_suite.py --m1infer build/src/cli/m1infer --gates subagent \
    --models Qwen3.5-4B --allow-skip
# direct CLI form:
build/src/cli/m1infer bench --model /path/to/Qwen3.5-4B.gguf \
    --warm-prefix --subagent-handoff \
    --subagent-main-tokens 8192 --subagent-sub-tokens 2048 \
    --prefix-store-dir /tmp/subagent-prefix-store --prefix-store-gib 2 \
    --max-tokens 8
```

The CLI prints a `subagent_handoff ...` summary line with the main prefix and
suffix lengths, TTFT before/after, restored `cache_n`/`prompt_n`,
`prefix_spill_ms`/`prefix_restore_ms`, sub-agent TTFT, spill/restore bytes and
store counters.

**Model coverage / limitation:** the scenario is wired for the qwen35 dense
bench path (Qwen3.5-4B) and for `qwen4exp` (Qwen4-35B-A3B) through the
runner-owned `Qwen4ExpPrefixPool` - KV Pages on full-attention layers,
SSM/PLE Prefix Checkpoints on recurrent layers, and the persistent Prefix Store
(serve's Prefix State path). `qwen4exp` Prefix State requires Q8_0 KV Pages, so
`--kv-f16` is rejected for these modes, and the deterministic
`--prefix-store-evict-test` / `--prefix-store-64k-bench` sub-modes remain
unwired. The qwen35moe / gemma4moe / gemma4 dense bench paths also exit 2 with
an explicit message. The suite reports those as SKIP, never a silent cold run.

Measured 2026-12-21 on Qwen4-35B-A3B (Metal Expert-Streamed, Q8_0 KV): main
prefix 8192 tokens, 64-token suffix, 2048-token sub-agent prompt. The restored
main turn reported `restored=1`, `main_after_cache_n=8192`,
`main_after_prompt_n=64` (suffix only, no re-prefill); spill 3842 ms / 858 MiB,
restore 178 ms / 148 MiB. The `vm.swapusage` growth was **not** 0.00 MiB on this
host (3988 -> 6835 MiB): the machine already held ~3.9 GiB of swap and other
processes were resident, and the growth was reclaimed after the process exited.
The recorded run is therefore `swap_ok=false` / `would_gate_pass=false` with
the other two criteria true; a quiet-machine rerun is required to settle the
swap criterion.

`scripts/benchmark_baseline.py` (the legacy baseline collector) was updated
from llama-swap's `GET /unload` + `GET /running` to m1infer's synchronous
`POST /unload` + `GET /status` (`active_model`), and its process sampler now
also tracks `m1infer` serve processes (`$M1INFER_BASE_URL` overrides the
target URL).

## Real-world OpenCode Quiet-Run pass (`--opencode`)

To capture real agentic-session metrics (system prompt, tool schemas, multi-turn
cache reuse, and warm-prefill behavior past `indexer_top_k`) alongside the
synthetic Quiet-Run prefill matrix, pass `--opencode` to
`scripts/prefill_quiet_run.py`:

```bash
python3 scripts/prefill_quiet_run.py --models qwen4 --opencode \
    --opencode-timeout 300 --out /tmp/quiet_run_opencode.json
```

Pass C launches an isolated `m1infer serve` instance and runs
`opencode --standalone --auto --prompt ...` using temporary `OPENCODE_CONFIG`
and `OPENCODE_DB` files (leaving the user's real `~/.config/opencode/` and
`~/.local/share/opencode/opencode.db` untouched). Because OpenCode configs can
disable HTTP timeouts, `--opencode-timeout` always enforces an external wall
timeout. The JSON report records `models.<key>.opencode` with per-turn TTFT,
cold/warm `prefill_tps`, `decode_tps`, `cache_reuse_ratio`, tool-call/error
counts, host swap delta, and clean `POST /unload` status.
