# Qwen3-Next-80B-A3B External Draft (`Qwen2.5-0.5B`) Quiet Run Go/No-Go Gate

> **Issue**: #243 (parent Spec #237)
> **Status**: **OPT-IN ONLY** (pending exclusive idle-host Quiet Run on `Qwen3-Next-80B-A3B-Instruct-IQ4_XS` + `qwen2.5-0.5b-instruct-q4_k_m.gguf`)

## Policy

External speculative decoding for `Qwen3-Next-80B-A3B` using `Qwen2DraftRunner` (`#242`) + `GdnRollbackSnapshot` (`#239`) + captured GDN-only rejection replay + in-place tail KV Page rollback + batched `M = K+1` MoE verification is **wired and synthetically parity-verified**, and remains **opt-in** via `--draft-model <path>` or `models.json` `"draft_model"` until a strict idle-host Quiet Run passes on **both** agent and code prompts:

- **Default enablement gate**: Enable by default in `serve` **only if** net end-to-end Quiet Run decode tok/s beats non-speculative `Qwen3-Next-80B-A3B` (post-`#227`) on **both** agent and code prompts, with `0.00 MiB` macOS swap growth inside the `13.5 GiB` Memory Ledger and exact greedy token parity across Cold Prefill and branched Warm Prefix Turns.
- **If only code wins** (or neither beats baseline): Keep external draft **opt-in** via `--draft-model` / `models.json` with adaptive `K` (`1..4`, starting at `3`).
- **Greedy parity invariant**: Speculative decoding runs only at `temperature == 0` with exact argmax verification, sequential FP32 GDN recurrence (`gdn_chunk_scan`), batched `M`-row LM head, and exact GDN/KV/draft rollback. Prompts exceeding the draft KV pool (`> 4094` tokens) cleanly fall back to standard `decode_step`.

## Memory Budget Breakdown (`<= 13.5 GiB` Memory Ledger)

`Qwen2DraftRunner` is loaded **before** `ExpertStreamedModelPool::load`, and `draft_bytes + speculative_rollback_budget_bytes` is deducted from the Expert Cache capacity budget up front so `ExpertCache` shrinks cleanly inside the `13.5 GiB` ceiling without risking `std::bad_alloc` or macOS swap growth:

| Component | Category | Budget / Footprint | Notes |
| --- | --- | --- | --- |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` weights + scratch + Q8_0 draft KV | `Weights` / `Scratch` / `PrefixState` | `<= 650 MiB` | Enforced by `kQwen2DraftMaxTotalBytes` in `Qwen2DraftRunner::load()` |
| `GdnRollbackSnapshot` (FP32 GDN + conv1d pre-verify snapshot) | `Scratch` | `75.4 MiB` | Lazily allocated on first speculative round (`0` bytes when inactive) |
| Captured per-layer GDN replay inputs (`qkv`, `alpha`, `beta` for `M <= 5`) | `Scratch` | `2.9 MiB` | Eliminates full 48-layer MoE/attention replay on rejection |
| Expert Cache headroom delta | `Caches` | `~ -600 to -725 MiB` | Deducted before `ExpertStreamedModelPool::load`; monitor `expert_cache_hit_rate` delta |
| Unload / Model-Swap release | All | `0` bytes | `draft_runner->unload()` + `rollback_snapshot_.release()` + `gdn_replay_buf_.release()` + `moe_pool.unload()` |

Note on special tokens: `Qwen2DraftRunner` masks the 4 mismatched special token IDs (`151665-151668`) to `-inf` so they are never proposed as draft tokens.

## Exact Quiet Run Gate Commands

Ensure the host is idle (no concurrent builds, tests, or other loaded models), AC-powered, and record `sysctl vm.swapusage` before and after each run.

### 1. Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4 --target m1infer
```

### 2. Baseline (Non-Speculative, Post-`#227`)

```bash
M=/Users/justin/models/gguf/Qwen3-Next-80B-A3B-Instruct-IQ4_XS/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf
D=/Users/justin/models/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf

# Agent prompt (Cold Prefill)
sysctl vm.swapusage
./build/src/cli/m1infer bench \
  --model "$M" \
  --prompt "<agent prompt>" \
  --temperature 0 --max-tokens 128 --max-memory-gib 13.5
sysctl vm.swapusage

# Code prompt (Cold Prefill)
./build/src/cli/m1infer bench \
  --model "$M" \
  --prompt "<code prompt>" \
  --temperature 0 --max-tokens 128 --max-memory-gib 13.5
sysctl vm.swapusage
```

### 3. External Draft Candidate (Adaptive `K`, `1..4`)

```bash
# Agent prompt (adaptive K)
sysctl vm.swapusage
./build/src/cli/m1infer bench \
  --model "$M" \
  --draft-model "$D" \
  --temperature 0 --max-tokens 128 --max-memory-gib 13.5 \
  --prompt "<agent prompt>"
sysctl vm.swapusage

# Code prompt (adaptive K)
./build/src/cli/m1infer bench \
  --model "$M" \
  --draft-model "$D" \
  --temperature 0 --max-tokens 128 --max-memory-gib 13.5 \
  --prompt "<code prompt>"
sysctl vm.swapusage

# Branched Warm Prefix Turn parity check
./build/src/cli/m1infer bench \
  --model "$M" \
  --draft-model "$D" \
  --warm-prefix --branch-suffix " Now give a brief summary." \
  --temperature 0 --max-tokens 64 --max-memory-gib 13.5 \
  --prompt "<agent prompt>"
```

Optional fixed-`K` sweep (`--spec-k 1|2|3|4`) can be appended to measure verify cost `V` and acceptance rate as a function of `K`.

### 4. Opt-In `serve` Configuration (`models.json`)

```json
{
  "id": "qwen3-next-80b-a3b",
  "path": "/Users/justin/models/gguf/Qwen3-Next-80B-A3B-Instruct-IQ4_XS/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf",
  "draft_model": "/Users/justin/models/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf"
}
```

Or via CLI override:

```bash
./build/src/cli/m1infer serve \
  --model /Users/justin/models/gguf/Qwen3-Next-80B-A3B-Instruct-IQ4_XS/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf \
  --draft-model /Users/justin/models/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --max-memory-gib 13.5
```

## Decision Matrix (Pending Live Quiet Run)

| Prompt | Baseline tok/s | Spec tok/s (adaptive K) | Speedup | Accept Rate | Draft ms | Verify ms (`V`) | Rollback ms | Cache Hit Delta | Swap Delta (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Agent | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Code | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

**Checklist before finalizing verdict:**
- [ ] Exact `generated_token_ids` match between baseline and `--draft-model` on both prompts (Cold Prefill + Branched Warm Prefix Turn).
- [ ] `ledger_reserved_after_release=0` and `POST /unload` `< 50 MiB`.
- [ ] `0.00 MiB` macOS swap growth inside `13.5 GiB` Memory Ledger.
- [ ] Net speedup `> 1.0x` on **both** agent and code prompts (else keep opt-in via `--draft-model` / `models.json`).
