---
status: accepted
---

# Adaptive 4,096-token prefill chunks for Expert-Streamed models

ADR-0004 and ADR-0007 lock a global `2,048`-token prefill chunk size and
chunk-boundary abort contract. Measurements in Spec #199 showed that while
**RAM-Resident** models (`Qwen3.5-4B`, `Gemma-4-12b`) are flat across `512` to
`4,096`-token chunks (`≤ 0.4%`), **Expert-Streamed** Mode-A prefill does not
admit experts into the **Expert Cache**, so every prefill chunk re-streams the
full model's routed experts from storage. Doubling the chunk to `4,096` tokens
on `4K+` prompts cut redundant NVMe reads in half and measured `+16.2%` prefill
throughput on `Qwen3-Next-80B-A3B` and `+4.0%` on `Gemma-4-26B-A4B`.

We will amend ADR-0004 and ADR-0007 so default prefill chunk sizing splits by
**Residency Mode**: **RAM-Resident** models keep `2,048`-token chunks, while
**Expert-Streamed** models default to `4,096`-token chunks whenever the
**Memory Ledger** has headroom for the larger activation scratch, stepping down
along `4,096 → 2,048 → 1,024 → 512` under macOS memory pressure before
returning `503`. Disconnect polling and abort-boundary **Prefix Checkpoint**
preservation still run at every chunk boundary.

## Considered Options

- **Keep global `2,048` default and leave `4,096` as a manual `--chunk-size`
  flag**: Leaves `+4–16%` long-prompt MoE prefill throughput on the table for
  default `serve` sessions.
- **Raise the global default to `4,096` for all models**: Increases peak
  activation scratch on dense models for zero measured gain (`-0.3%` on
  `Gemma-4-12b`).
- **Admit Mode-A prefill experts into the Expert Cache**: Recovers only
  `cache / model` (~`20%` on `Qwen3-Next`) while polluting hot decode experts.

## Consequences

- **Expert-Streamed** models gain up to `+16%` throughput on `≥ 4,096`-token
  **Cold Prefills** and large **Warm Prefix Turn** suffixes by halving full-pass
  expert streaming.
- Peak activation scratch increases slightly on **Expert-Streamed** models
  (accounted in the **Memory Ledger** before sizing the **Expert Cache**), and
  worst-case client-abort latency on a long MoE **Cold Prefill** doubles from
  one `2,048`-token chunk to one `4,096`-token chunk.
- `4,096`-token periodic **Prefix Checkpoints** align cleanly 1:1 with the new
  **Expert-Streamed** chunk boundary.
