# Expert Cache hit rate and I/O overlap (#222)

**Spec:** #199 · **Ticket:** #222 · **Parent:** #207 · **Date:** 2026-12-23
**Machine:** Apple M1 Mac mini (8-core GPU), 16 GB unified memory, AC power.
**Branch:** `ticket/222-expert-cache-io` off `integration/spec-199-work`.
**Models:** Qwen3.6-35B-A3B (IQ4_XS), Gemma-4-26B-A4B (IQ4_NL), prompt-file
workload (393 / 410 tokens), 64-token decode, greedy, KV Q8_0.

This note makes the Expert Cache hit rate honest per phase, then evaluates the
three lever families the backlog ranked here: admission/eviction, pread overlap
and Prefill Staging Ring sizing.

## Method

- Quiet Run protocol: one model at a time, serialized runs, median of 2–3
  repetitions, `uptime` sampled around every run and `pmset -g therm` after each
  block.
- **Contention label:** background load on this shared host (`opencode`, the
  agent harness, `WindowServer`) kept the 1-minute load average between 1.5 and
  2.5 for every run in this note. The suite threshold is 2.0, so these are
  **contended** runs, labelled and kept, not dropped. Only deltas above 2% are
  read as signal.
- The prompt is the fixed agent prompt repeated eight times. It is a 393-token
  prompt for Qwen and 410 for Gemma, so prefill runs in Mode A (≥256 tokens) and
  decode runs in Mode B, which is exactly the phase boundary being measured.
- Per-phase hit rates are deltas of `ExpertCache::Stats` around the prefill call
  and the decode loop (new `expert_cache_prefill_*` / `expert_cache_decode_*`
  fields on the CLI summary line). The aggregate fields are unchanged.

## Honest hit rate: `peek()` in the Mode-A slot-table scan

The Mode-A prefetch path builds a full expert→slot table by probing all 256
experts of the layer. It used `cache.lookup()`, which (a) increments
`stats_.hits/misses`, (b) bumps the TinyLFU frequency sketch and (c) moves the
entry to the MRU end of its SLRU segment, promoting it after enough scans. That
scan is not a cache request: it only decides whether an expert is resident for
the GPU-resolved route table.

Verified in the code before changing it: the scan runs after the layer's joined
command buffer has completed and after `pending_dispatch_scope_.reset()`
(`qwen35moe_runner.cpp:809`, `gemma4moe_runner.cpp:842`), and Mode A opens no
`DispatchScope`. `lookup()` therefore pins nothing there, so `peek()` returns
the same slot with no policy mutation. Other `lookup()` sites (Mode B decode,
`plan_mode_a` in the wave fallback) run on real routed experts and keep their
policy effect.

Measured on the CLI summary line, Qwen3.6-35B-A3B, same prompt, ring at the old
832 MiB cap:

| | aggregate hit | prefill hits / misses | prefill hit | decode hit |
| --- | ---: | ---: | ---: | ---: |
| `lookup()` scan | 0.51 | 0 / 10240 | 0% | 75.98% |
| `peek()` scan | 0.76 | 0 / 0 | — | 75.98% |

The 10240 phantom misses are exactly `40 layers × 256 experts` per prefill
sweep. On this cold single-turn run the scan deflated the aggregate by counting
table probes as misses; on a warm prefill (serve, second turn, multi-turn agent
use) the same scan counts every resident expert as a hit and promotes it, which
is the hit-rate inflation the deep-dive described. After the change the
aggregate equals the decode rate, and the prefill phase contributes no policy
samples in the prefetch path because Mode A performs no admission by design.

## Experiments

Each row is a median over 2–3 runs of the same prompt/workload; deltas are
against that model's baseline in the same block. All runs contended (see
Method).

### Qwen3.6-35B-A3B (ring already fits a whole layer at 832 MiB)

| Experiment | Setting | Prefill tok/s | Decode tok/s | Delta | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| baseline | 4 I/O workers, 832 MiB ring, probation 1/5 | 55.77 | 5.22 | — | — |
| pread overlap | 8 I/O workers | 54.43 | 5.23 | prefill −2.4% | **Reject** |
| ring sizing | 512 MiB | 21.90 | 5.27 | prefill −60.7% | **Reject** |
| ring sizing | 1200 MiB | 55.68 | 5.25 | −0.2% / +0.7% | **Reject** (no change: full ring already fits) |
| admission | probation 1/10 | 56.15 | 5.21 | +0.7% / −0.1% | **Reject** |
| admission | probation 1/3 | 56.11 | 5.21 | +0.6% / −0.2% | **Reject** |

### Gemma-4-26B-A4B (full ring is ~1.0–1.1 GiB: the 832 MiB cap forced serial waves)

| Experiment | Setting | Prefill tok/s | Decode tok/s | Delta | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| baseline | 4 workers, 832 MiB ring, probation 1/5 | 53.08 | 4.95 | — | — |
| pread overlap | 8 workers | 53.55 | 4.94 | prefill +0.9% | **Reject** |
| ring sizing | 900 / 1000 MiB | 53.9 / 54.1 | 4.97 / 4.92 | still waves | **Reject** |
| ring sizing | 1100 MiB | 83.80 | 4.97 | prefill **+57.9%** | **Keep** |
| ring sizing | 1200 MiB | 82.40 | 4.96 | prefill **+55.3%** | **Keep** |
| ring sizing | 1280 MiB (final) | 83.84 | 4.94 | prefill **+57.9%**, decode −0.2% | **Keep** |
| ring sizing | 1800 MiB | 83.62 | 4.96 | no further gain | reference |
| admission | probation 1/10 | 53.45 | 4.95 | +0.7% / −0.1% | **Reject** |

The ring threshold is between 1000 and 1100 MiB, i.e. the point where a whole
layer of Gemma experts fits per side. Below it, `maybe_prefetch()` returns
inactive and the layer falls back to the serial wave loop (load wave → run wave
→ wait, repeated), which costs ~2.8 s of the 7.7 s prefill. Above it, the
double-buffered prefetch overlaps layer *n+1*'s I/O with layer *n*'s GPU work.
Decode does not move even at an 1800 MiB ring: the Expert Cache has slack on
this workload, so the bytes moved from cache to ring are free here.

## Change kept

`kExpertStreamedMaxStagingBytes` 832 MiB → 1280 MiB
(`src/core/include/m1infer/core/expert_streamed.hpp`), so a full expert layer
fits per ring side on the 16 GB MoE packs. Gemma-4-26B-A4B prefill median went
from 53.08 to 83.84 tok/s (**+57.9%**, far above the 2% bar) with decode flat
(4.95 → 4.94 tok/s, within noise). Qwen3.6-35B-A3B, Qwen3-Next-80B-A3B and
Qwen4-35B-A3B are unchanged: their full ring already fit at 832 MiB (Qwen) or
still exceed even 1280 MiB (Qwen3-Next, Qwen4), and their decode hit rates were
identical at 832 and 1200 MiB in this workload.

## Rejected / no-go

- **More I/O workers (4 → 8):** flat to −2.4%. The four `F_NOCACHE` workers
  already saturate the queue at this miss rate.
- **Smaller staging ring (512 MiB):** −60.7% prefill on Qwen. The wave count
  explodes; the ring is not over-sized.
- **Probation segment share (1/5 → 1/10 or 1/3):** within noise on both models.
  Decode hit rate was 0.7598 (Qwen) and 0.8778 (Gemma) in every configuration,
  so the SLRU/TinyLFU split is not the limiter at these hit rates.

## Remaining headroom

- The wave fallback is still fully serial for models whose full ring exceeds
  1280 MiB (Qwen3-Next-80B-A3B, Qwen4-35B-A3B measured here). Pipelining wave
  *i+1*'s I/O against wave *i*'s GPU work on the second ring side is the next
  version of this lever; it needs the ring-side lifetime audit from the backlog
  first.
- Prefill hit rate is now undefined in the prefetch path (no admission). If a
  routed-only prefill hit metric is wanted, it should be counted explicitly
  (`contains()` over the routed distinct set) rather than by reusing the
  slot-table scan.
- Decode is still ~24% misses on Qwen and ~12% on Gemma at this workload; the
  joined-CB decomposition says the exposed event wait is the remaining term,
  which grouped optimistic decode (backlog sub-lever 3) attacks next.
