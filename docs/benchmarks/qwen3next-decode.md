# Qwen3-Next-80B-A3B decode baseline (#203)

**Spec:** #198 · **Ticket:** #203 · **Date:** 2026-12-23
**Machine:** Apple M1 (8-core GPU), 16 GiB unified memory, AC power.
**Model:** `/Users/justin/models/gguf/Qwen3-Next-80B-A3B-Instruct-IQ4_XS/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf`
**Engine:** `m1infer bench` (Metal, Expert-Streamed, Q8_0 KV, default 13.5 GiB budget).
**Raw row:** [`m1-16gb-baseline.json`](m1-16gb-baseline.json) under
`workload_tiers`.

## 1. The ~28 tok/s bmoe reference is prefill, not decode

The spec quotes "bmoe ~28 tok/s" from
`~/models/gguf/bench-logs/qwen3next-tune.txt`. That file is written by
`~/models/gguf/tune.sh`, which scrapes the **last** `tok/s` number out of each
bmoe log:

```sh
gen=$(grep -oE '[0-9.]+ tok/s' "$log" | tail -1)
```

The last such number in the log is the parenthetical prefill rate on the
`bmoe: answer:` line, not the answer rate:

```
bmoe: answer: 128 tokens at 6.3 tok/s, prompt 250 tokens prefilled in 8.8 s (28 tok/s, 2073 MiB read), ...
```

The matching `/completion` JSON confirms it: `prompt_per_second` is 28.45
while `predicted_per_second` is 6.33. Every tune line reads `gen=28` because
every configuration prefilled at ~28 tok/s; the decode numbers in the same
logs range from 5.9 to 8.7 tok/s.

So the honest bmoe decode reference for this model is **~6.3-6.6 tok/s
(base flags)** to **~8.7-9.2 tok/s (`--cache-mb 10240`)**, not 28 tok/s. A
0.95x floor against 28 tok/s (26.6 tok/s) is not reachable by an
Expert-Streamed runner on this machine, and the 80B-A3B model does ~4x fewer
tok/s than that under bmoe itself.

Fresh same-host, same-prompt comparison (`bmoe-server` 0.59.0,
`~/models/gguf/bench-generic.sh`, 986 generated tokens):

| Engine | Expert cache | Decode tok/s | Cache hit |
|---|---:|---:|---:|
| bmoe | 4096 MiB | 6.61 | 73% |
| bmoe | 10240 MiB | 9.16 | 86% |
| m1infer | ~8.9 GiB (default budget) | **5.38** (medium median) | 90% |

## 2. Quiet Run procedure

Per the GLOSSARY **Quiet Run** definition: one model at a time, no parallel
builds/tests, N repetitions, every sample kept, contention labelled.

```sh
./build/src/cli/m1infer bench \
  --model /Users/justin/models/gguf/Qwen3-Next-80B-A3B-Instruct-IQ4_XS/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf \
  --temperature 0 --tier {short|medium|long}
```

`--tier` sets the generated-token budget (256 / 1024 / 4096); the prompt is the
13-token default. Around each run we recorded the 1-minute load average
(`uptime`), the `vm.swapusage` delta and `pmset -g therm`; a sample is
*contended* when load > 2.0, swap grew, or a thermal/CPU limit was reported.
The raw logs and the parser are session artifacts; the summary is reproduced
in the JSON row, and the commands above re-create it.

Note: on this model the answer ends at `<|im_end|>` after ~905 tokens, so the
medium and long tiers both generate 905 tokens. Only `short` (256) differs.

## 3. m1infer samples

(all samples, contended ones included)

| Tier | Samples (tok/s) | Median | Expert-cache hit rate | Contention |
|---|---|---:|---:|---|
| short | 5.60, 5.71, 5.60, `0.01*` | **5.60** | 0.87 | one sample load 2.27 + swap +19.9 MiB; `*` host slept mid-run (invalid, kept) |
| medium | 5.65, 5.36, 5.38 | **5.38** | 0.90 | one sample load 2.39 and swap +129 MiB |
| long | 5.38, 5.36, 5.35 | **5.36** | 0.90 | two samples load 2.17 / 2.03 |

Every valid sample lands in 5.35-5.71 tok/s, so the median is stable even
though several samples crossed the contention threshold. No thermal or CPU
power limit was reported at any point.

## 4. Verdict

- Floor as written in #203 (0.95x of 28 tok/s = 26.6): **FAIL** - measured
  ~5.4 tok/s (0.19x). The reference is a prefill number (see section 1).
- Target as written (1.0x of 28): **FAIL**, same reason.
- Floor against bmoe's real decode: **FAIL** - 5.38 / 6.61 = **0.81x**
  (0.95x requires 6.28 tok/s); against the tuned 10 GiB bmoe cache,
  5.38 / 9.16 = 0.59x.
- Target against bmoe's real decode (>= 1.0x): **FAIL**.

Quiet Run labelling: the load average crossed 2.0 on samples in every tier and
swap grew on one medium (+128.7 MiB) and one short (+19.9 MiB) sample, so the
row is marked **contended**. One short sample ran while the host was suspended
(17401 s wall, 0.01 tok/s): it is recorded with its reason and excluded from
the median, not silently dropped. Every valid sample is 5.35-5.71 tok/s, so
the medians are stable despite the contention.

## 5. Open questions

- Which bmoe number should be the parity reference: base flags (6.61 tok/s)
  or the tuned 10 GiB cache (9.16 tok/s)? The spec's 28 tok/s should be
  corrected either way.
- The remaining gap to bmoe is per-layer MoE dispatch/GEMV cost at M=1, not
  expert I/O (the cache hit rate is already 0.90 and `moe.io_wait` is ~0.02% of
  decode). Closing it is a kernel-level task, not a measurement one.
