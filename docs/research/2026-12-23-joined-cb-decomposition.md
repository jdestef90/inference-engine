# Decomposing the joined MoE command buffer (#221)

**Spec:** #199 · **Ticket:** #221 · **Parent:** #207 · **Date:** 2026-12-23
**Machine:** Apple M1 Mac mini, 16 GB, AC power, one model at a time.
**Branch:** `ticket/221-joined-cb-decomposition` off `integration/spec-199-work`.

The joined decode command buffer holds layer *n-1*'s MoE encoder and layer
*n*'s attention encoder, so the existing stage table records the whole wait
twice: as `moe.L<n-1>.moe_deferred` in the Qwen runner and as `moe.L<n>.attn`
in the Gemma runner. Those two names were the same 84% / 91% bucket. This note
reports what is actually inside it.

## Method

- Qwen3.6-35B-A3B (IQ4_XS) and Gemma-4-26B-A4B (IQ4_NL), greedy
  (`--temperature 0`), prompt `"Explain why unified memory helps."`, 8
  generated tokens, KV Q8_0.
- Two profiled runs per model (`M1INFER_STAGE_PROFILE=1`), aggregated. Hit
  rates were 0.43 (Qwen) and 0.49 (Gemma) on these short runs, so the split is
  a cold-ish-cache picture, not the 0.97 steady state.
- Greedy token ids are identical with and without profiling, and across both
  profiled runs, for both models.

## Mechanism (what this GPU can actually do)

`MTLCounterSampleBuffer` **cannot** sample a compute or blit encoder on this
M1: `sampleCountersInBuffer:atSampleIndex:withBarrier:` asserts "not supported
on this device", and `supportsCounterSampling:` is true only for
`MTLCounterSamplingPointAtStageBoundary`
(`AtDispatchBoundary`, `AtBlitBoundary`, `AtDrawBoundary` are all false).
A per-dispatch timestamp inside one encoder is therefore unavailable with
Metal 3, and the Metal 4 `writeTimestampWithGranularity:intoHeap:atIndex:` API
is a different command model the engine does not use.

What *does* work is the stage-boundary sample buffer attachment on a compute
pass (`MTLComputePassDescriptor.sampleBufferAttachments`): a compute pass can
timestamp its own start and end. The implementation therefore splits the
joined encoder into one sampled compute pass per phase **inside the same
command buffer** (no extra command buffer, no extra host wait), and orders the
passes with an `MTLFence` (`updateFence:` at the end of one pass,
`waitForFence:` at the start of the next). Without the fence the passes are not
ordered for aliased memory and the greedy output changes; with it the output
is bitwise identical. All of this is inert unless `M1INFER_STAGE_PROFILE` is
set and the device supports the timestamp counter set.

Phase sample layout is fixed (two timestamps per phase) so one sample buffer
is reused across layers:

| phase | stage suffix | contents |
| --- | --- | --- |
| routed | `joined_moe` | routed GEMV/GEMM + residual adds (shared expert too in the Qwen warm collapse) |
| shared | `joined_shared` | Qwen `run_shared_expert`; Gemma dense branch + router + norms |
| attention | `joined_attn` | attention math (Qwen also includes its router) |
| gap | `joined_gap` | joined GPU span not covered by a sampled pass |

`event_wait` is the one phase without a GPU timestamp. `GPUStartTime` is taken
*after* the shared-event wait (verified: a 50 ms event wait is outside the
command buffer's GPU span), so the wait is reported as the host-observed
exposure `wall(commit..complete) - GPU span`. It is an upper bound that also
contains command-buffer queueing.

## Results

Per joined command buffer, from the two profiled runs of each model. "GPU
span" is the `moe_deferred` total; the event wait is outside it.

### Qwen3.6-35B-A3B

| component | ms / CB | share of GPU span |
| --- | ---: | ---: |
| routed GEMV/GEMM (+ residual) | 1.988 | 57.6% |
| attention (+ router) | 1.405 | 40.7% |
| shared expert | 0.080 | 0.2% |
| gap | 0.053 | 1.5% |
| **GPU span** | **3.37** | 100% |
| exposed event wait (host-observed, upper bound) | 6.016 | — |

`n` = 720 joined waits; shared expert was in the joined buffer only 60 times
(the rest of the shared-expert work runs in the separately timed `wave1`
command buffer).

### Gemma-4-26B-A4B

| component | ms / CB | share of GPU span |
| --- | ---: | ---: |
| routed MoE (+ FFN finish) | 3.250 | 61.6% |
| attention math | 1.227 | 23.2% |
| dense branch + router + norms | 0.714 | 13.5% |
| gap | 0.089 | 1.7% |
| **GPU span** | **5.28** | 100% |
| exposed event wait (host-observed, upper bound) | 7.874 | — |

`n` = 522 joined waits.

## Reading the split

- **The opaque bucket is not one thing.** On the GPU it is roughly 58/41
  routed/attention for Qwen and 62/23/14 routed/attention/dense for Gemma. The
  old attribution could not tell those apart.
- **At these hit rates the wait is dominated by expert I/O, not compute.**
  The exposed event wait (6.0 / 7.9 ms per waiting buffer) is about twice the
  GPU span. This is consistent with the backlog's "I/O-bound at low hit
  rate" read and with `io_wait` being near zero: the host is blocked on the
  command buffer while the GPU waits on the event.
- **Shared expert is negligible for Qwen** (it is pipelined in `wave1`), but
  the Gemma dense branch is a sixth of the joined GPU work.
- **Attention is a real second term**, not a rounding error: 41% of the Qwen
  joined span and 23% of Gemma's. The Qwen number includes the GPU router and
  finalize dispatches, so it is an upper bound on pure attention.

## Caveats

- Encoder splitting with a fence changes the GPU command stream *under
  profiling only*; the measured phase times include the fence/barrier cost
  (the `joined_gap` row covers the uncovered part). The production path is
  untouched and outputs match.
- `event_wait` is host-observed (see above), so treat it as an upper bound on
  the expert-I/O event wait.
- Two short cold-ish runs per model; the shares should be re-checked at a high
  hit rate, where the event wait shrinks and the compute split dominates.

## Backlog feedback (#207 ranking)

Sub-lever 1 ("decompose the joined CB") is done, and it re-ranks the rest:

1. **Expert Cache hit rate / pread overlap stays #1.** The exposed event wait
   is the largest measured component of the joined wait at 0.43-0.49 hit.
2. **Attention moves up.** At 23-41% of the joined GPU span it is no longer a
   6% footnote; Qwen's number includes the router, so the router/finalize
   dispatches are also worth a look (sub-lever 7).
3. **Routed gather-GEMM remains the largest compute term** (58-62%), which is
   consistent with the #220 isolation microbenchmark being the right way to
   judge further GEMM work.
4. Shared-expert work is not worth ranking on Qwen (0.2%); the Gemma dense
   branch (13.5%) is the one to watch there.
