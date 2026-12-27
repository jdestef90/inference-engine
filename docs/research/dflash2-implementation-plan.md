# DFlash 2 Speculative Decoding — Architecture Review & Implementation Plan

**Date:** 2026-12-27
**Targets:** `Qwen3.6-35B-A3B` (`qwen35moe`) and `Qwen4-35B-A3B` (`qwen4exp`)
**Host Budget:** Apple M1 (8-core GPU), 16 GiB unified memory (`13.5 GiB` default `MemoryLedger`, `14.0 GiB` max, `swap_delta_mib == 0`)
**Status:** Read-only research & architecture review (no source files modified)

---

## 1. Executive Summary & Go / No-Go Verdict

**Verdict: Conditional GO — start with Stage 1 (`M = K+1` target verify + rollback) on `Qwen3.6-35B-A3B`, then Stage 2 (`DFlash2Runner` at Q8_0 / Q4_0), then Stage 3 (`serve` integration + `Qwen4-35B-A3B` port).**

Why DFlash 2 directly attacks `m1infer`'s measured bottleneck:
- From [`cross-engine-matrix-2026-12-24.md`](../benchmarks/cross-engine-matrix-2026-12-24.md) and [`moe-decode-attribution.md`](../benchmarks/moe-decode-attribution.md), `m1infer` already matches or beats `bmoe`'s Expert Cache hit rates (`0.97 vs 0.94` on `Qwen3.6`, `0.93 vs 0.88` on `Qwen4`). I/O is **not** the primary steady-state bottleneck.
- Steady-state decode on `Qwen3.6-35B-A3B` is **~124 ms/tok** (`8.1–8.3 tok/s`): ~75 ms serial `M=1` GEMV floor + ~49 ms across **49 command-buffer waits/token** (`48` encoders for 41 layers). Whole-token miss-free optimism never opens at `0.97` hit rate (~10–15 misses/token across 320 routed experts).
- A lightweight 5–6 layer parallel block-diffusion **DFlash 2** drafter proposing `K = 4..6` tokens in a **single Metal command buffer** amortizes both the 41-layer CB round-trips and shared MoE/dense weight reads across the accepted block.
- On 16 GiB M1, **Q8_0** draft weights displace only **~0.28 GiB** (`Qwen3.6`) to **~0.41 GiB** (`Qwen4`) from the `ExpertCache` (and **~0.16–0.23 GiB** at Q4_0/Q4_K_M), well inside the `13.5 GiB` `MemoryLedger` ceiling with zero swap.
- **Crucial codebase insight:** `m1infer` already built most of the speculative-verify foundation (`forward_verify_batch`, `no_admit` Prefill Staging Ring isolation, `GdnReplayRollback`, `moe_*_small_m`, `Qwen4ExpHybridSpecSession`, `drive_speculative_turn`). The primary blockers are:
  1. `moe_small_m_dedup` and `moe_*_small_m` in `shaders/50_moe_gemm.metal` are hardcoded to **`M <= 4` (`K <= 3`)**.
  2. `GdnReplayRollback::restore_conv_and_trim` in `src/core/gdn_rollback.cpp` restores `ple_conv` to **`base_seq_len_`** instead of `base_seq_len_ + accepted` on partial accepts (`qwen4exp`).
  3. Split-K partials in `fa_paged_q8_0` and `si_gather_attention_q8_0` omit a `q_idx` offset (`n_splits > 1` is `M == 1` only).
  4. Target hidden-state tap capture, the `DFlash2Runner` backbone (two-tap grouped dynamic causal conv + low-rank pairwise selector), and the companion-model `MemoryLedger` lifecycle do not yet exist.

---

## 2. DFlash 2 Architecture & Primary-Source Citations

### Primary Sources
- **DFlash paper (foundation):** *DFlash: Block Diffusion for Flash Speculative Decoding* — [arXiv:2602.06036](https://arxiv.org/abs/2602.06036)
- **DFlash 2 announcement & engine:** Inco AI — [inco.ai/blog/dflash2](https://inco.ai/blog/dflash2/) and [github.com/incoai/splash](https://github.com/incoai/splash) (Splash targets M3+ Apple Silicon; `m1infer` implements the same algorithm natively for M1 within `MemoryLedger`).
- **Official / community checkpoints on Hugging Face:**
  - [`incoai/Qwen3.6-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2) (and original DFlash [`z-lab/Qwen3.6-35B-A3B-DFlash`](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash))
  - [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
  - GGUF quantization reference: [`incoai/Qwen3.8-27B-DFlash2-GGUF`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF)
- **Framework references:** vLLM DFlash 2 docs ([vllm.ai](https://vllm.ai/)), SGLang DFlash (`--speculative-algorithm DFLASH`), and `llama.cpp` (`--spec-type draft-dflash`).

### Key Architectural Mechanics
Unlike autoregressive drafters (EAGLE-3, sequential `nextn` MTP), DFlash drafts an entire block of tokens in a single parallel forward pass conditioned on target hidden states injected into its attention KV cache. **DFlash 2** adds two mechanisms to fix suffix quality decay and incoherent independent slot picks:
1. **Grouped Dynamic Causal Convolutions (`conv_kernel_size = 2`):** Short, two-tap causal dynamic convolutions placed before and after attention/MLP sublayers. Projections of the hidden state modulate a learned base kernel (shared across channel groups), enabling adjacent block positions to exchange local context inside one parallel pass without crossing block boundaries.
2. **Low-Rank Pairwise Path Selector (`selector_top_k = 16`, `selector_rank = 256`):** Instead of independently taking `argmax` at each position, each slot retains its top-16 unary candidates. A low-rank bilinear transition score combines unary logits with predecessor-conditioned codebooks (`A`, `B` modulated by a context gate `H`) in parallel across the candidate matrix, followed by a tiny sequential walk (`K <= 7`, `16×16` transitions — trivial on CPU) to extract a coherent draft chain.

### Verified Checkpoint & Tensor Contract Table

| Property | `incoai/Qwen3.6-35B-A3B-DFlash2` | `incoai/Qwen4-35B-A3B-DFlash2` / `RadixArk/Qwen4-35B-A3B-Dflash2` |
|---|---|---|
| **Architecture** | `DFlash2DraftModel` (`model_type: "qwen3"`) | `DFlash2DraftModel` (causal GQA decoder) |
| **Distribution format** | `.safetensors` (BF16) — convert offline to `.m1pack` / GGUF | `.safetensors` (BF16, 81 tensors) — convert offline to `.m1pack` / GGUF |
| **Parameters** | ~263M (526.25 MB BF16) | 395,158,784 (~395.16M BF16) |
| **Draft layers** | `6` | `5` |
| **Hidden size** | `2048` | `2048` |
| **Attention geometry** | GQA (with SWA ring buffer) | 16 Q heads, 2 KV heads |
| **Vocab / shared tensors** | `248,320` (shares target `token_embd.weight` & `output.weight`) | Shares target `token_embd.weight` & `output.weight` |
| **`block_size`** | `8` (1 anchor + up to 7 draft proposals) | `8` (1 anchor + up to 7 draft proposals) |
| **`mask_token_id`** | `248077` | Check checkpoint `config.json` at ingest time |
| **`target_layer_ids`** | `[1, 6, 11, 16, 22, 27, 32, 37]` (8 layers) | `[19, 23, 27, 31, 35]` (5 layers, 0-based) |
| **Dynamic conv** | `conv_kernel_size = 2` (grouped causal, pre/post attn & MLP) | `conv_kernel_size = 2` (grouped causal, pre/post attn & MLP) |
| **Selector** | `selector_top_k = 16`, `selector_rank = 256` | `selector_top_k = 16` (some variants `32`), `selector_rank = 256` |
| **Weight size @ FP16/BF16** | ~502 MiB (`0.49 GiB`) | ~754 MiB (`0.74 GiB`) |
| **Weight size @ Q8_0** | ~267 MiB (`0.26 GiB`) | ~400 MiB (`0.39 GiB`) |
| **Weight size @ Q4_0 / Q4_K_M** | ~141–148 MiB (`0.14 GiB`) | ~212–225 MiB (`0.21–0.22 GiB`) |

### Operational Caveats
- **Quantization on SWA layers:** Community GGUF benchmarks (`incoai/Qwen3.8-27B-DFlash2-GGUF`) generally report `Q4_K_M` matching `Q8_0` acceptance while halving size; however, **keep dynamic-conv weights, norms, `fc` projection, and selector matrices (`A`, `B`, `H`) in FP16/BF16** (they are tiny — only a few MiB) and quantize only the dense attention/MLP projections to Q8_0 or Q4_0/Q4_K_M. Validate acceptance rate delta between Q8_0 and Q4_0 on `Qwen3.6-35B-A3B` before defaulting to Q4_0.
- **Hidden-state taps:** Taps are only required for the **prefill tail** (last few tokens / prompt tip) and **accepted decode tokens** (rows `0..accepted` from the verify pass). Rejected draft tokens' taps are discarded.
- **Thinking mode (`<think>` / reasoning):** Acceptance length drops ~20–25% during free-form reasoning chains compared to structured/coding/math outputs (where DFlash 2 typically reaches ~5.0–5.8 accepted tokens/step). Pair with `AdaptiveDraftController` so `K` automatically steps down during high-entropy thinking tokens.
- **Chat template alignment:** DFlash 2 reuses the target's tokenizer, embeddings, and chat template verbatim; any mismatch in special/thinking token formatting directly degrades draft alignment.

---

## 3. Exact 13.5 GiB / 14.0 GiB MemoryLedger & Latency Budget

### MemoryLedger Footprint (Additive Over Target Runner)

All companion allocations must be accounted in `MemoryLedger` (`src/core/include/m1infer/core/memory_ledger.hpp`):

| Allocation | Category | `Qwen3.6-35B-A3B` | `Qwen4-35B-A3B` |
|---|---|---:|---:|
| Draft weights (**Q8_0**, recommended start) | `Weights` | ~267 MiB | ~400 MiB |
| *(Draft weights @ Q4_0 / Q4_K_M alt)* | `Weights` | *(~148 MiB)* | *(~225 MiB)* |
| *(Draft weights @ FP16/BF16 alt)* | `Weights` | *(~502 MiB)* | *(~754 MiB)* |
| SWA KV ring buffer (512 tok, F16, 2 KVh × 128d) | `PrefixState` | 3.0 MiB | 2.5 MiB |
| Target hidden-state tap buffer (`M <= 8`, F16) | `Scratch` | 0.25 MiB (8×8×2048×2 B) | 0.16 MiB (5×8×2048×2 B; 0.64 MiB if 4 HC streams) |
| Draft activations + selector scratch (`M <= 8`) | `Scratch` | ~12 MiB | ~12 MiB |
| `ReplaySSM` delta (`M=4 -> M=7`) | `Scratch` | +3.5 MiB (`4.70 -> 8.23 MiB`) | +3.5 MiB (`5.01 -> 8.54 MiB`) |
| **Total displaced from `ExpertCache` (Q8_0)** | — | **~286 MiB (0.28 GiB)** | **~419 MiB (0.41 GiB)** |
| **Total displaced from `ExpertCache` (Q4_0/Q4_K_M)** | — | **~167 MiB (0.16 GiB)** | **~244 MiB (0.24 GiB)** |

**Verdict on `MemoryLedger`:** Displacing `0.28–0.41 GiB` (~165–240 expert slots at `1.69 MiB/slot`) from the multi-GiB `ExpertCache` easily fits under the `13.5 GiB` default ceiling (`14.0 GiB` max). No swap risk as long as `draft_weights_bytes` is carved out **before** `compute_expert_streamed_budget(...)` runs — matching the exact pattern already used in `src/server/real_engine.cpp:600-649` for `qwen2` draft and `gemma4-assistant`.

### Optimal Block Size (`K`, `M = K + 1`) vs. `ReplaySSM` & Unique Expert Union

For MoE layers with `256` experts and `top_k = 8`, the expected unique experts routed in a single layer for `M` verify tokens is `E(M) = 256 × (1 − (248/256)^M)`:

| `K` (drafts) | `M = K+1` | Expected unique experts/layer | `E(M)/E(1)` | `ReplaySSM` (`Qwen3.6`) | `ReplaySSM` (`Qwen4`) | Notes |
|---:|---:|---:|---:|---:|---:|---|
| `0` | `1` | 8.0 | 1.0× | — | — | Baseline decode (~124 ms/tok) |
| `3` | `4` | 30.5 | 3.8× | **4.70 MiB** | **5.01 MiB** | Current `small_m` & `<= 6 MiB` limit |
| **`4`** | **`5`** | **37.6** | **4.7×** | **5.88 MiB** | **6.19 MiB** | Fits `<= 6 MiB` on `Qwen3.6`; low miss growth |
| **`5`** | **`6`** | **44.4** | **5.5×** | **7.05 MiB** | **7.36 MiB** | Likely sweet spot for structured/code |
| **`6`** | **`7`** | **51.0** | **6.4×** | **8.23 MiB** | **8.54 MiB** | Best when acceptance length ≥ 4.5 |
| `7` | `8` | 57.4 | 7.2× | 9.40 MiB | 9.71 MiB | Full DFlash 2 block; higher miss-ring pressure |

- Note: Even at `M = 8`, `ReplaySSM` (`9.40–9.71 MiB`) is still **6.5× smaller** than the full FP32 `GdnRollbackSnapshot` (`62.81–63.13 MiB`).
- **Recommendation:** Cap Stage 1/2 at **`M <= 6` (`K <= 5`)** initially and benchmark `K ∈ {3, 4, 5, 6, 7}` in Stage 2/3. Default `ReplaySSM` budget can be raised from `6 MiB` to `10 MiB` behind an explicit config parameter (0 bytes when speculative decoding is inactive).

---

## 4. `m1infer` Codebase Gap Analysis

| Component / File | Status | Findings & Exact Symbols |
|---|---|---|
| `src/core/include/m1infer/core/spec_policy.hpp` & `src/core/spec_policy.cpp` | **Ready** | `AdaptiveDraftController`, `SpecDecodeStats`, `verify_greedy_speculative_lazy`, `verify_greedy_speculative_logits` are model-agnostic and zero-alloc. |
| `src/core/include/m1infer/core/suffix_drafter.hpp` | **Ready** | `SuffixDrafter` & `Qwen35SuffixSpeculator` already exercise the exact `forward_verify_batch(..., no_admit=true, record_replay=true)` + `GdnReplayRollback` seam. Keep as zero-RAM fallback/hybrid tier! |
| `src/server/include/m1infer/server/spec_turn_driver.hpp` | **Ready** | `SpecTurnHooks` & `drive_speculative_turn` handle stop-token & reasoning-close rollback via one `rollback_to_index(keep_emitted)` contract. |
| `src/core/qwen35moe_runner.cpp` (`forward_verify_batch`, `rollback_replay_to`, `admit_accepted_verify_experts`) | **Needs Extension** | Verify + `no_admit` + `record_replay` + accepted-only expert admission already exist (`lines 1850-1900`). **Needs:** optional hidden-state tap capture hook at `target_layer_ids = [1,6,11,16,22,27,32,37]` during prefill tail & verify pass. |
| `src/core/qwen4exp_metal_runner.cpp` (`eval_logits_and_streams_batch_f32`, `Qwen4ExpHybridSpecSession`) | **Needs Extension** | Already supports `no_admit`, `record_replay`, `rollback_replay_to`, `admit_accepted_verify_experts` (`lines 1954-2030, 3270-3320`). **Needs:** (1) raise deferred-FFN wait guard from `n_tokens <= 4` (`line 1668`) to `n_tokens <= 8`; (2) tap hook at `target_layer_ids = [19,23,27,31,35]`; (3) DFlash 2 fallback branch alongside `SuffixDrafter` / `nextn`. |
| `src/core/gdn_rollback.cpp` (`GdnReplayRollback`) | **Needs Fix (Bug)** | `gdn_decode_coalesced_record` + `gdn_rollback_inverse` work for arbitrary `M`. **Bug found (`lines 735-740`):** `restore_conv_and_trim()` unconditionally restores `ple_conv` to **`base_seq_len_`** instead of `base_seq_len_ + accepted`. For `qwen4exp`, partial accepts (`0 < accepted < M`) must reconstruct/replay the accepted `accepted` rows of `ple_conv` (matching `conv_state` anchor + extra logic, or keeping the per-token `ple_conv_in` rows which are tiny). |
| `shaders/50_moe_gemm.metal` (`moe_small_m_dedup`, `moe_*_small_m`) & `src/metal/moe_kernels.mm` | **Needs Extension (Blocker)** | Hardcoded to **`M <= 4`**: `MoESmallMUnique.k_idx[4]` (`line 973`), `x_offsets[4]` / `sum_g[4][4]` (`lines 1284-1286`), and host dispatch `num_tokens <= 4u` (`moe_kernels.mm:281, 421`). For `M = 5..8`, it currently falls back to the 64-row prefill `moe_gate_up_gemm`! **Fix:** generalize `MoESmallMUnique` to `uint k_idx[8]` (still 1 byte-packed `token_mask`) and run two 4-token accumulator tiles in the kernel (to avoid register spilling on M1) for `M = 5..8`. |
| `shaders/15_gemv_batch.metal` | **Ready** | Already has `gemv_batch_*` (F32/F16/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL/IQ3_S) and `kernel_mul_mv_mma_*` handling arbitrary `M = 1..8+`. Check dispatch heuristics for `M = 5..8` (avoid `_m1` variants). |
| `shaders/flash_attention.metal` (`fa_paged_q8_0`) | **Ready (Split-K off)** | Supports multi-query causal decode (`q_idx = tgid.x * tg_size.y + sg`, `q_pos = p.q_start_pos + q_idx`, `k_end_full = min(p.kv_len, q_pos + 1)`). **Caveat (`line 223`):** `n_splits > 1` partials buffer omits `q_idx`, so force `n_splits = 1` when `M > 1` (already fine at short/medium contexts). Optional optimization later: tile `M` queries sharing loaded Q8_0 KV pages. |
| `shaders/gated_delta_net.metal` | **Ready** | `gdn_decode_coalesced_record` (`lines 362-499`) and `gdn_rollback_inverse` (`lines 504-566`) already loop cleanly over arbitrary `p.n_tokens` and unwind `p.n_tokens - 1 .. accepted`. |
| `shaders/60_ple.metal` & `src/core/ple_table_cache.cpp` | **Needs Extension** | `ple_conv1d` and `ple_conv_state` (`lines 500-550`) handle `M > 1` forward cleanly. Needs the `ple_conv` partial-accept rewind fix noted in `gdn_rollback.cpp` above. |
| `shaders/sparse_indexer.metal` | **Ready (Split-K off)** | `si_scores` (`m = tgid.y`), `si_topk` (`m = tgid.x`), and `si_gather_attention_q8_0` (`q_idx`) all handle `M > 1`. **Caveat (`lines 425, 442`):** `n_splits > 1` + `si_gather_combine` are strictly `M == 1`; force `n_splits = 1` for `M > 1`. |
| `src/core/qwen4exp_nextn.cpp` & `src/core/gemma4_mtp.cpp` | **Reference Patterns** | `gemma4_mtp.cpp` (`gemma4_mtp_within_pinned_budget`) and `real_engine.cpp:306-320, 418-439` show the exact companion-model `MemoryLedger` lifecycle (`draft_weights_bytes` carved out before `ExpertCache` sizing). |
| `DFlash2Runner` + `.m1pack`/GGUF loader + dynamic conv + low-rank selector | **Missing** | New component to implement in Stage 2. |

---

## 5. Phased Implementation Roadmap

### Stage 1: Target `M = 5..8` Verify + Rollback Parity (No Draft Model Yet)
Goal: Prove that `Qwen3.6-35B-A3B` can verify `M = 5..8` tokens in one batch faster than `M` serial `M=1` steps, with **bitwise greedy parity**.
1. **Generalize small-M MoE kernels to `M <= 8`** in `shaders/50_moe_gemm.metal` and `src/metal/moe_kernels.mm`:
   - Extend `MoESmallMUnique` (`k_idx[8]`) and split `M = 5..8` into two 4-token passes inside the same weight-block load loop (or templated `M_TILE=4`) so weights are still read once per unique expert without register spilling on M1.
   - Update `moe_kernels.mm` dispatch thresholds from `<= 4u` to `<= 8u`.
2. **Enforce `n_splits = 1` for `M > 1`** in `fa_paged_q8_0` and `si_gather_attention_q8_0` callers.
3. **Fix `ple_conv` partial-accept rewind** in `GdnReplayRollback` (`src/core/gdn_rollback.cpp`) for `qwen4exp` (capture the extra `ple_conv_in` rows or replay the accepted `a` rows on rollback).
4. **Update `GdnReplayLayout` default cap** to support `max_verify_tokens = 8` (still lazy: 0 bytes when inactive).
5. **Oracle / Suffix test:** Run `Qwen35SuffixSpeculator` with `max_k = 4, 5, 6, 7` and a synthetic oracle drafter (feeds ground-truth `M=1` tokens) to measure exact `ms/verify_step(M)` and confirm bitwise parity.

### Stage 2: Standalone `DFlash2Runner` + Hidden-State Tap
Goal: Load an official DFlash 2 drafter, tap target hidden states, and execute one-CB parallel drafting + low-rank path selection.
1. **Offline weight conversion script** (`scripts/convert_dflash2_pack.py`): Convert `incoai/Qwen3.6-35B-A3B-DFlash2` safetensors → compact `.m1pack` (Q8_0 and Q4_0 variants; keep norms, `fc`, dynamic-conv kernels, and selector `A`/`B`/`H` in FP16/BF16).
2. **Target hidden-state tap hook** on `Qwen35MoeRunner`: Lightweight optional callback/buffer capturing `[M, d_model]` FP16 at `target_layer_ids = [1, 6, 11, 16, 22, 27, 32, 37]`. Active only when a drafter is attached (zero overhead otherwise).
3. **`DFlash2Runner`** (`src/core/dflash2_runner.hpp/.cpp` + small Metal kernels in `shaders/dflash2.metal` or `30_ops.metal`):
   - `fc` projection + norm over concatenated target taps.
   - 5–6 causal GQA layers with bounded **SWA KV ring buffer** (256–512 tokens, ledger-tracked).
   - **Two-tap grouped dynamic causal conv** kernel (pre/post attention & MLP).
   - Shared target `token_embd.weight` and `output.weight` (zero duplicate VRAM — pass raw buffer views from target pool).
   - **Low-rank pairwise path selector:** Compute unary top-16 candidates per slot on GPU (reuse `40_topk.metal`), then run the `16×16` rank-256 transition scoring + sequential greedy walk on CPU (`< 0.1 ms` for `K <= 7`).
4. **Unit & acceptance benchmark:** Compare Q8_0 vs Q4_0 draft acceptance length (`accepted_tokens/step`) and draft latency (`ms/draft_cb`) across coding, math, chat, and `<think>` prompts.

### Stage 3: `serve` Integration + `Qwen4-35B-A3B` Port + Hybrid Coexistence
1. **Companion-model `MemoryLedger` lifecycle** in `src/server/real_engine.cpp`:
   - Carve out `draft_weights_bytes` + SWA KV + scratch before `compute_expert_streamed_budget(...)`, mirroring `qwen2` draft and `gemma4-assistant`.
   - Support unloading cleanly on `POST /unload` and Model-Swap Turns.
2. **Wire `DFlash2Speculator` onto `drive_speculative_turn`** (`src/server/include/m1infer/server/spec_turn_driver.hpp`):
   - **Coexistence policy:** Check `SuffixDrafter` first (0 ms, 0 GPU cost for copy/repetition spans) → fall back to `DFlash2Runner` on suffix miss → fall back to `M=1` decode when `AdaptiveDraftController` drops to `K = 0`.
3. **Port to `Qwen4-35B-A3B`:**
   - Raise deferred-FFN wait guard in `qwen4exp_metal_runner.cpp:1668` from `n_tokens <= 4` to `n_tokens <= 8`.
   - Tap `target_layer_ids = [19, 23, 27, 31, 35]` (with HC stream mix/projection before storing).
   - Reuse `Qwen4ExpHybridSpecSession` structure (optionally keeping `nextn` disabled when DFlash 2 is loaded to save compute/memory).

---

## 6. Verification Gates

| Stage | Gate | Pass Criterion |
|---|---|---|
| **Stage 1** | Bitwise greedy parity (`M=5..8` vs `M=1`) | **100% identical token IDs** on `Qwen3.6-35B-A3B` across partial accepts `a ∈ [0, K]` and full accepts `a = K+1` (both `qwen35moe` and `qwen4exp` with `ple_conv`). |
| **Stage 1** | `ReplaySSM` rollback accuracy | Post-rollback state & logits match fresh `M=1` decode to `max_abs_diff <= 1e-4` (or bitwise token match) across 200+ steps. |
| **Stage 1** | Verify step scaling | `ms/verify_step(M=5) < 2.2 × ms/decode(M=1)` (i.e., `< ~270 ms` at `124 ms` baseline on `Qwen3.6`). |
| **Stage 2** | Draft latency | Single-CB `DFlash2Runner` draft pass **`<= 18 ms`** (Q8_0/Q4_0, `M = 6..8`, 6 layers) including selector walk. |
| **Stage 2** | Acceptance length | **`accepted_tokens/step >= 2.8`** on general chat/prose and **`>= 4.0`** on code/structured prompts (`K = 5..7`). |
| **Stage 2** | Quantization gate | Q4_0 draft adopted only if `accepted_tokens/step` stays within **`>= 0.95×`** of Q8_0. |
| **Stage 3** | Quiet Run memory gate | `swap_delta_mib == 0.0` at default `13.5 GiB` `MemoryLedger` ceiling for both `Qwen3.6-35B-A3B` and `Qwen4-35B-A3B`. |
| **Stage 3** | End-to-end speedup gate | **`>= 1.5×`** Quiet-Run decode tok/s vs current `M=1` baseline (`>= 12.5 tok/s` on `Qwen3.6-35B-A3B`, `>= 10.8 tok/s` on `Qwen4-35B-A3B`). |

---

## 7. Risk Register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| `M=5..8` unique-expert union spikes SSD misses in Staging Ring | Medium | High | Keep `no_admit=true` isolation; cap `K` via `AdaptiveDraftController` gated on `ExpertCache` hit rate; test `K = 3..7` empirically. |
| `ple_conv` partial-accept rewind bug causes silent drift on `Qwen4` | High (confirmed in `gdn_rollback.cpp:735-740`) | High | Fix and unit-test partial `ple_conv` rewind in Stage 1 before enabling Stage 3 `Qwen4` port. |
| `Q4_0` / `Q4_K_M` degrades acceptance on SWA or dynamic-conv layers | Medium | Medium | Keep dynamic-conv, norms, `fc`, and selector tensors in FP16/BF16; gate Q4_0 on `>= 0.95×` Q8_0 acceptance. |
| Register spilling in `moe_*_small_m` when widened to `M=8` | Medium | Medium | Process `M = 5..8` in two 4-token accumulator tiles reusing the single weight-block load per expert. |
| Thinking mode (`<think>`) drops acceptance below break-even | High | Low | `AdaptiveDraftController` drops `K` to `0..2` automatically when rolling acceptance falls below threshold; zero regression vs `M=1`. |
| Duplicate `output.weight` / `token_embd.weight` wastes ~418+ MiB | Low | High | Borrow raw buffer pointers from the target `ExpertStreamedModelPool` (same pattern as `Qwen4ExpNextnHead`'s `external_output_raw`). |
