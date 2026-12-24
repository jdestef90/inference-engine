# Cross-Engine Quiet-Run Comparison Matrix (#219)

**Date:** 2026-12-24 · **Host:** Apple M1 (8-core GPU), 16 GiB unified memory, AC power
**Raw data:** [`cross-engine-matrix-2026-12-24.json`](cross-engine-matrix-2026-12-24.json)
**Protocol:** Q8_0 KV, greedy (`temperature = 0.0`), 3 repetitions per cell, one engine at a time. Prompt: `"Explain why Apple Silicon unified memory helps local LLM inference."` Medium tier (`n = 1024`) for `Qwen3.5-4B`, `Gemma-4-12b`, `Gemma-4-26B-A4B`, and `Qwen3.6-35B-A3B`; short tier (`n = 256`) for `Qwen4-35B-A3B` and `Qwen3-Next-80B-A3B`. All temporary `.m1pack` Weight Packs were rebuilt per model and deleted immediately after measurement (`42 GiB` free before and after).

> **Note on host cleanup & binaries:** Before this run, a pre-existing `bmoe-server-0.59.0` daemon (PID 88618) was saturating swap (`6.35 GiB`) and was stopped so the matrix ran cleanly with `swap_delta_mib = 0.0` on almost every sample. `build/src/cli/m1infer` was rebuilt from `HEAD` (`cc7a595`) specifically before `Qwen3-Next-80B-A3B` because the Dec 22 binary predated the `qwen3next` merge (`33987f7`); the first 5 models were measured with the Dec 22 build (all 5 supported). Every `bmoe` sample crossed `load_avg_1m > 2.0` (`2.7–4.3`) solely from `bmoe`'s own multi-threaded CPU I/O/compute workers while `swap_delta_mib <= 0.0` — labeled `CONTENDED` per the Quiet-Run rule and kept.

## Summary Matrix (3-rep medians)

| Model | Tier (`n`) | Variant | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Expert Hit | Packed/Raw (decode) | vs Ref (decode) | Quiet Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen3.5-4B** | medium (1024) | `m1infer` raw | 11.52 | 22.84 | 525.3 | — | — | 0.66x llama | QUIET |
| | | `m1infer` `.m1pack` | 11.52 | 22.98 | 522.2 | — | **1.00x** | 0.66x llama | QUIET |
| | | `llama-server` | 17.54 | 49.86 | 260.7 | — | — | 1.00x | QUIET |
| **Gemma-4-12b** | medium (1024) | `m1infer` raw | 3.41 | 5.63 | 2307.4 | — | — | 0.52x llama | QUIET |
| | | `m1infer` `.m1pack` | 3.41 | 5.22 | 2492.0 | — | **1.00x** | 0.52x llama | CONTENDED (`swap +97.9 MiB` rep 1) |
| | | `llama-server` | 6.52 | 17.77 | 731.5 | — | — | 1.00x | QUIET |
| **Gemma-4-26B-A4B** | medium (1024) | `m1infer` raw | 5.45 | 4.25 | 2824.4 | 0.97 | — | 0.51x matched / 0.55x 4 GiB | QUIET |
| | | `m1infer` `.m1pack` | 5.36 | 4.53 | 2649.3 | 0.97 | **0.98x** | 0.50x matched / 0.54x 4 GiB | QUIET |
| | | `bmoe` 4 GiB | 9.93 | 11.94 | 1088.6 | 0.91 | — | — | CONTENDED (`load 3.8–4.3`) |
| | | `bmoe` 10 GiB (matched) | 10.72 | 12.75 | 1019.7 | 0.98 | — | 1.00x | CONTENDED (`load 3.7–4.2`) |
| **Qwen3.6-35B-A3B** | medium (1024) | `m1infer` raw | 8.14 | 4.49 | 2674.2 | 0.97 | — | 0.52x matched / 0.75x 4 GiB | QUIET |
| | | `m1infer` `.m1pack` | 8.33 | 5.00 | 2398.4 | 0.97 | **1.02x** | 0.53x matched / 0.76x 4 GiB | QUIET |
| | | `bmoe` 4 GiB | 10.91 | 10.90 | 1192.9 | 0.82 | — | — | CONTENDED (`load 2.7–3.2`) |
| | | `bmoe` 10 GiB (matched) | 15.73 | 13.68 | 950.5 | 0.94 | — | 1.00x | CONTENDED (`load 3.3–3.8`) |
| **Qwen4-35B-A3B** | short (256) | `m1infer` raw | 6.83 | 3.77 | 3448.0 | 0.93 | — | 0.69x matched / 0.76x 4 GiB | CONTENDED (`load 2.6–3.0`) |
| | | `m1infer` `.m1pack` | 7.17 | 4.16 | 3125.4 | 0.93 | **1.05x** | 0.72x matched / 0.80x 4 GiB | CONTENDED (`load 2.1` rep 1) |
| | | `bmoe` 4 GiB | 9.00 | 9.03 | 1439.8 | 0.82 | — | — | CONTENDED (`load 2.6–3.1`) |
| | | `bmoe` 10 GiB (matched) | 9.90 | 8.34 | 1559.6 | 0.88 | — | 1.00x | CONTENDED (`load 2.7–3.1`) |
| **Qwen3-Next-80B-A3B** | short (256) | `m1infer` raw | 5.42 | 3.01 | 3985.0 | 0.87 | — | 0.59x matched / 0.81x 4 GiB | CONTENDED (`load 2.3–2.5`) |
| | | `m1infer` `.m1pack` | 5.88 | 3.31 | 3625.1 | 0.87 | **1.08x** | 0.64x matched / 0.88x 4 GiB | QUIET |
| | | `bmoe` 4 GiB | 6.72 | 6.19 | 2100.9 | 0.71 | — | — | CONTENDED (`load 2.8–4.0`) |
| | | `bmoe` 10 GiB (matched) | 9.13 | 5.92 | 2194.6 | 0.83 | — | 1.00x | CONTENDED (`load 2.9–3.0`) |

## Verdict

`m1infer` currently **loses on decode and short-prompt prefill across all six models** (`0.52–0.66x` vs `llama-server` on the two RAM-Resident dense models, and `0.50–0.72x` vs matched-memory `10 GiB` `bmoe` on the four Expert-Streamed MoEs, or `0.54–0.88x` vs default `4 GiB` `bmoe`). The **Weight Pack (`.m1pack`)** is neutral on dense models (`1.00x` decode) and consistently positive on the larger MoEs (`1.02x` on `Qwen3.6-35B-A3B`, `1.05x` on `Qwen4-35B-A3B`, `1.08x` on `Qwen3-Next-80B-A3B`, and `+7–11%` short-prompt prefill across all four MoEs). Crucially, **`m1infer` matches or beats `bmoe`'s Expert Cache hit rate on three of the four MoEs** (`0.97 vs 0.94` on `Qwen3.6`, `0.93 vs 0.88` on `Qwen4`, `0.87 vs 0.83` on `Qwen3-Next`, and `0.97 vs 0.98` on `Gemma-4-26B`), proving that **compute/kernel/dispatch — not Expert Cache I/O — is the dominant bottleneck** on M1 and directly motivating the M=1 decode GEMV (`#225`/`#226`/`#227`), prefill (`#228`), and speculative decoding (`#237`) pushes.
