# MoE streaming benchmark results (16 GB M1 Mac mini, bmoe-server 0.59.0)

Harness: `bmoe-server` with `--ctx-size 131072`, `--auto --overlap`, 4 compute threads,
4 I/O threads, 4096 MiB expert cache unless noted; greedy requests. Full prompt = 3,802 tokens,
128 generated tokens; short prompt = 249 tokens. Runs gated on a quiet machine
(load < 3, no competing benchmark processes).

## NemoChonk-Nano-95B-A7B, IQ3_XXS (41.4 GB) - reference

- Best settings: Q8_0 KV, 4096 MiB cache. Generation 4.8 tok/s, prefill 58 tok/s at 128k.
- Cache 5120/6144 gave no speed gain; 3072, ubatch 512, KV q4_0 and 8 threads were worse.
- `--prefetch 2` neutral; `--ngram` fails (no KV rollback on the hybrid SSM model).

## Kimi-Linear-48B-A3B-Instruct, IQ4_XS (26.5 GB) - disqualified

- KV must be **F16**: head width 72 is not divisible by Q8_0's block size.
- Cache sweep (short prompt): 4096 -> 7.7 tok/s, 6144 -> 8.6, **8192 -> 10.2** (84% decode hits),
  10240 -> 9.8 (evicting). `-t 6`, `--io-threads 8`, `--prefetch 2` did not help.
- Full 3,801-token prefill: 42 tok/s. Footprint 2.6 GiB, peak RSS 10.8 GiB.
- **Blocker**: generation returns 0 tokens for prompts above ~2k tokens (works at 1,434,
  fails at 2,610 and 3,270). Unusable for agent work at 128k.
- Quality on short prompts: code, math, instruction and factual checks all correct.

## Qwen3-Next-80B-A3B-Instruct, IQ4_XS (42.8 GB) - current best

- Cache sweep: 4096 -> 6.3 tok/s (65% hit), 5120 -> 6.6, 6144 -> 7.4,
  **8192 -> 8.7** (88% decode hits), 10240 -> 8.7 (resident 8,412 MiB, no gain).
- `-t 6` (5.9), `--io-threads 8` (6.1) and `--prefetch 2` (6.3) were neutral or worse.
- Full prompt at cache 8192: **110 tok/s prefill, 8.0 tok/s generation, 79% cache hit**,
  13.2 GiB experts read, 45 s to ready, peak RSS 12.5 GiB, ~7.4 GiB compressed/swap.
- Quality: all four checks correct (code, math, instruction, capital).

## Qwen4-35B-A3B, IQ4_NL (31 GB)

- Cache sweep: 4096 -> 7.7 tok/s (74% hit), 5120 -> 8.7, **6144 -> 10.0** (92% decode hits),
  8192 -> 9.9 (resident 6,492 MiB, no gain). `-t 6` (7.6) worse; `--io-threads 8` (8.1) and
  `--prefetch 2` (8.2) marginal.
- Full prompt at cache 6144: **109 tok/s prefill, 9.4 tok/s generation, 84% cache hit**,
  6.3 GiB experts read, 34 s to ready, peak RSS 12.1 GiB, ~5.9 GiB compressed/swap.
- Quality: math, instruction and factual checks correct; the coding answer was correct in
  substance but has a latent `result[-1]` IndexError when one input list is empty (the other
  models guarded it with `not result or ...`).

## Final comparison (full prompt, each model at its best flags)

| Model | Quant | Disk | Best flags | Prefill | Gen | Hit | Peak RSS | Quality |
|---|---|---|---|---|---|---|---|---|
| NemoChonk-95B-A7B | IQ3_XXS | 41.4 GB | Q8_0 KV, cache 4096 | 58 | 4.8 | 27% | 9.8 GiB | 2/2 spot checks |
| Kimi-Linear-48B-A3B | IQ4_XS | 26.5 GB | F16 KV, cache 8192 | 42 | 10.2* | - | 10.8 GiB | 4/4, but **fails >2k ctx** |
| Qwen3-Next-80B-A3B | IQ4_XS | 42.8 GB | Q8_0 KV, cache 8192 | 110 | 8.0 | 79% | 12.5 GiB | 4/4 |
| Qwen4-35B-A3B | IQ4_NL | 31 GB | Q8_0 KV, cache 6144 | 109 | **9.4** | 84% | 12.1 GiB | 3/4 clean (code has edge-case bug) |

\* Kimi's 10.2 tok/s is on the 249-token prompt; it produces no output beyond ~2k tokens.

Fastest usable: **Qwen4-35B-A3B** (9.4 tok/s, smallest disk). Highest capacity of the fast
ones: **Qwen3-Next-80B-A3B** (81B total, 8.0 tok/s, cleaner quality checks).

