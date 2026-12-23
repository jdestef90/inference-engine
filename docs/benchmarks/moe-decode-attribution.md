# MoE decode attribution (#57)

Part of spec #48, ticket #57. This note attributes MoE decode wall time on the
two `Expert-Streamed` v1 models so the remaining gap to the decode floor is
spent on the largest lever instead of guessed.

## Method

- 16 GiB M1, Release build, `m1infer bench`, KV Q8_0, one model at a time.
- GPU time comes from each command buffer's own timestamps
  (`M1INFER_STAGE_PROFILE=1`, see [STAGE_DIAGNOSTICS.md](STAGE_DIAGNOSTICS.md)),
  so host scheduling does not leak into a stage.
- The host was shared with other agent work, so absolute tok/s varies between
  runs. The *split* below is what this note relies on.
- The "compute floor" is measured by forcing the optimistic single-command-
  buffer decode pass (`min_miss_free_tokens = 0`, a diagnostic only): it
  resolves routes on the GPU and never waits on expert I/O, so its stage time
  is the serial GEMV pipeline alone.

## Qwen3.6-35B-A3B

41 layers, `d_model` 2048, 256 experts, top-8, IQ4_XS.

64-token run, Expert Cache hit 0.82, per decode token:

| component | ms/token |
| --- | ---: |
| compute floor (one CB, no I/O wait, includes the LM head + top-k) | 75.0 |
| classic-path overhead (round trips, wave split, exposed I/O wait) | 23.0 |
| LM head + top-k | 9.0 |
| host encode / readback / admission (unattributed wall time) | ~11 |

Medium tier (1024 generated tokens, hit 0.97, 8.1 tok/s, 124 ms/token):

| stage | ms/token | note |
| --- | ---: | --- |
| per-layer joined CB waits (`moe_deferred`) | 76.7 | 1.92 ms x 40 layers |
| wave-1 CB (`wave1`) | 4.9 | cached experts + shared expert |
| tail CB including the LM head (`tail`) | 9.6 | |
| LM head in its own CB (`lm_head`) | 0.0 | appended to the tail CB |
| first-layer attention (`attn`) | 0.8 | |
| router readback | 0.2 | |
| unattributed (host encode, dispatch CPU, GPU idle between CBs) | ~31 | |
| of which measured host sections | 2.5 | slot-table build 1.73, wave lookup 0.71, admission 0.08 |

`waits_per_token` = 49 and `encoders_per_token` = 48 for 41 layers: the classic
path is one command-buffer round trip per layer, because the router's top-k
must reach the host before the MoE can be encoded and the missing experts
loaded. The optimistic pass removes those round trips (75 vs 98 ms/token) but
it can only run when no routed expert can miss: a token routes ~320 experts,
so at hit 0.96-0.97 it misses ~10-15 and the miss-free gate never opens, and a
miss would force a full-token replay.

## Gemma-4-26B-A4B

30 layers, `d_model` 2816, 128 experts, top-8, IQ4_NL, head_dim 512 with 8 KV
heads on the full-attention layers. This Expert Cache holds every expert, so
`all_experts_resident()` turns true after warm-up and the optimistic pass runs
(114 ms/token, ~3.8 ms/layer). The remaining cost is the warm-up tokens on the
classic path (5.5 ms/layer, dominated by attention and the previous layer's MoE
in the joined command buffer).

## What the split implies

- The dominant term is the serial GEMV pipeline, not host encoding. Effective
  weight bandwidth through the pipeline is ~14 GB/s while the standalone GEMV
  microbenchmark reaches ~55 GB/s, so the loss is in the many small,
  dependent dispatches per layer, not in one kernel.
- Further MoE GEMV row vectorization was already measured as a regression
  (#41); re-doing it is not a lever.
- Expert I/O is exposed inside the command buffer when a layer misses: the
  event wait is at the head of the miss encoder, so the GPU blocks for nearly
  the full read. At hit 0.96-0.97 the miss volume is small enough that this is
  a few ms/token.
- The per-layer command-buffer round trip is structural: layer `l + 1`'s
  attention needs layer `l`'s MoE output, and the host needs layer `l`'s
  routes before it can encode that MoE, so there is no independent GPU work to
  fill the bubble. The optimistic pass is the only way past it and it is gated
  on a miss-free prediction.

## Levers taken

- The LM head + top-k used to be a separate command buffer after the last
  layer's tail wait. It is now appended to the still-open tail encoder after
  an explicit barrier (`moe.tail` 9.6 ms includes it; `lm_head` no longer
  appears as its own wait). Measured effect on 64-token runs is within
  run-to-run noise on this shared host (interleaved medians 8.83 -> 8.92
  tok/s), but it removes one round trip per token and one GPU idle gap.

## Measured results (medium tier, one run each, hit 0.97)

| Model | Before (tok/s) | After (tok/s) | Floor |
| --- | ---: | ---: | ---: |
| Qwen3.6-35B-A3B | 8.02 | 8.05 | 10.5 |
| Gemma-4-26B-A4B | 5.44 | 5.45 | 8.5 |

## Remaining gap

Reaching 10.5 tok/s needs ~95 ms/token, i.e. below the 75 ms compute floor
plus the LM head only if the round-trip and host budget shrink to ~10 ms. The
honest read is that the floor needs a faster GEMV pipeline (fewer, larger
dispatches per layer) or a safe way to run the optimistic pass with misses,
not another host-side tweak.

## Second pass: attacking the round trips (#57 overhead)

Re-measured on `origin/main` (4b059d4) with the medium tier and a real prompt
(`--prompt "Explain why unified memory helps." --tier medium`, hit 0.97),
median of three: **8.02 tok/s** (8.01 / 8.02 / 8.05), ~125 ms/token, against
the 10.5 tok/s gate. The 75 ms compute floor is unchanged, so ~50 ms/token is
classic-path overhead and serialization.

Three changes were tried and their outcomes are recorded here so they are not
re-attempted:

1. **Split the joined tail+attention command buffer** so the host encodes
   layer `l + 1`'s attention while the GPU runs layer `l`'s MoE. A bare
   command-buffer boundary is *not* enough: the two buffers executed
   concurrently and the greedy output changed run to run (chunk-invariance
   cosine fell to 0.989-0.999). Adding a GPU-signalled/GPU-waited event made
   it deterministic and bitwise-correct, but **slower**: 8.15 tok/s vs 9.24
   for the same 64-token run without the split. Each extra command buffer
   costs roughly 0.3 ms of GPU scheduling on this machine, which is more than
   the host encode it hides. Do not split command buffers to overlap host
   work.
2. **Drop the wave-1 host wait** (double-buffering the wave id/weight rows and
   the slot table so the miss wave never rewrites what wave 1 reads). No
   wall-clock gain: `moe.L*.wave1` (~0.7 ms x ~10 miss layers) is GPU work the
   wait merely exposes, and the host has only tens of microseconds of work to
   overlap. It also needed the same GPU event to stay correct.
3. **Slot-table mirror** (landed): the per-layer 256-entry `cache.peek()` scan
   that fills the GPU slot table is now a `memcpy` from a host mirror kept
   current by a cache slot-change hook. This was the only safe host-side win:
   **8.02 -> 8.14 tok/s** (8.12 / 8.14 / 8.14), ~123 ms/token, hit 0.97.

What this implies: host work is now ~0.3 ms/token, so even eliminating all of
it leaves decode above 120 ms/token. The gate is reachable only by making the
optimistic whole-token pass viable in the presence of misses (e.g. GPU-
initiated demand loading of a missed expert while the pass stays in one
command buffer, or a cheap per-layer replay), not by removing round trips
around the classic path.
