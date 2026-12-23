# Grouped optimistic decode (#223)

**Spec:** #199 · **Ticket:** #223 · **Parent:** #207 · **Date:** 2026-12-23
**Machine:** Apple M1 Mac mini (8-core GPU), 16 GB unified memory, AC power.
**Branch:** `ticket/223-grouped-optimistic-decode` off `integration/spec-199-work`.
**Model:** Qwen3.6-35B-A3B (IQ4_XS), prompt file 698 tokens, 32-token decode,
greedy, KV Q8_0.

The optimistic whole-token decode command buffer is the only structure that
removes per-layer round trips, but one miss forces a full-token replay. This
note measures whether splitting it into `G` layer groups and replaying only the
missed group reaches the 2% bar at a realistic Expert Cache hit rate.

## Method

- Prototype (env-gated, default off): `M1INFER_OPTIMISTIC_GROUPS=G` splits the
  token into `G` layer groups. Each group is one command buffer with one wait.
  At each group boundary the SSM states of that group's layers (and, for
  `g > 0`, the hidden activation) are snapshotted on the host. A group whose
  GPU-written per-layer miss flags are set is restored and replayed through the
  classic per-layer path; a clean group just replays the Expert Cache
  promotions the classic path would have done. `M1INFER_OPTIMISTIC_STATS=1`
  dumps the per-layer miss histogram and the snapshot/restore cost on stderr.
- Greedy parity: the md5 of `generated_token_ids` is identical for classic and
  every `G`.
- Quiet Run protocol: serialized GPU runs, one model at a time, 3 runs per
  configuration, median reported. `uptime` was sampled around every run:
  1-minute load average 1.5-1.9 throughout, so all runs are **contended**
  (the suite threshold is 2.0) and labelled as such. No thermal warning
  (`pmset -g therm`). The deltas below are far larger than the 2% noise bar.
- Expert Cache decode hit rate was 0.7056 in every run (same prompt, same
  cache), which is the realistic regime the ticket asks about.

## Miss distribution

32 tokens, hit rate 0.7056, per-layer optimistic miss count over those 32
tokens (40 layers, `M1INFER_OPTIMISTIC_STATS=1`):

```
29,28,32,28,30,30,26,23,28,27,22,25,26,26,23,27,24,26,25,24,
27,25,24,30,25,27,25,26,28,26,28,24,25,25,26,22,25,26,24,23
```

Every layer misses on 22-32 of 32 tokens (69-100%). A layer has ~8 routed
expert requests per token, so at a 0.70 hit rate `0.70^8 ≈ 6%` of layers are
expected to be clean, matching this histogram. Misses are **uniform across
layers**, not clustered, so the first missed group is almost always group 0
and a "replay from the first miss" scheme replays almost the whole token.

Measured group replay fraction (higher is worse):

| G | group passes | group replays | replay fraction |
| ---: | ---: | ---: | ---: |
| 1 | 32 | 32 | 100% |
| 4 | 128 | 128 | 100% |
| 8 | 256 | 252 | 98.4% |
| 20 | 640 | 591 | 92.3% |
| 40 | 1280 | 1039 | 81.2% |

More groups reduce the replay fraction slowly, but each group adds a wait and
a snapshot boundary, so the cost rises faster than the benefit falls.

## SSM snapshot / restore cost

The full pre-token SSM state is `conv + ssm` per hybrid layer. Snapshot and
restore are host `memcpy` over unified memory, measured around the copies:

| G | snapshot µs / token | restore µs / token |
| ---: | ---: | ---: |
| 1 | 6907 | 5657 |
| 4 | 6715 | 5373 |
| 8 | 6829 | 5248 |
| 20 | 6484 | 4563 |
| 40 | 7121 | 4359 |

The cost is ~12 ms per token for a snapshot plus restore, independent of `G`
(the same bytes are copied, just split differently), i.e. ~5-6% of a decoded
token's wall time at these rates. It is paid even when no group misses, so it
is pure overhead on top of the replay.

## Decode A/B (median of 3)

| Configuration | Decode tok/s (median) | Delta vs classic |
| --- | ---: | ---: |
| classic per-layer path | **4.58** | — |
| grouped G=4 | 3.26 | **−28.8%** |
| grouped G=8 | 3.18 | **−30.6%** |
| grouped G=20 (1 run) | 2.95 | −35.6% |
| grouped G=40 (1 run) | 2.88 | −37.1% |

Greedy parity: `generated_token_ids` md5 `3242833391c2a2841b6e7aa8e3976735`
for classic and for G = 1, 4, 8, 20, 40.

## Verdict: no-go

No `G` clears 2%; every grouped configuration is 29-37% *slower* than the
classic path at a 0.70 hit rate. The mechanism is simple and matches the miss
histogram: at realistic hit rates essentially every group misses (98-100% for
small `G`), so the optimistic pass is paid and then replayed almost every time.
Grouping only shrinks the replay unit; it cannot make the pass pay when the
working set does not fit, and the extra waits plus ~12 ms/token of SSM copying
make it worse. The optimistic path only wins when the working set is fully
resident, which the existing gate already detects (`all_experts_resident()`);
grouping adds nothing there.

## Remaining headroom

- The real fix is not replay granularity but **repair without replay**: load
  the missed experts and re-run only the group's GPU pass, ideally with the
  load overlapped across groups. That needs the miss known before the group is
  encoded, which the single-command-buffer structure does not provide; it
  would need a per-group wait anyway and the I/O overlap the classic pipeline
  already has.
- Hit rate remains the dominant lever (see
  [`2026-12-23-expert-cache-io.md`](2026-12-23-expert-cache-io.md)); at 0.70
  the optimistic structure cannot pay back its replay.
