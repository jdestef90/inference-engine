# Zero-RAM Prompt-Lookup Speculation & Small-M Verify for Expert-Streamed MoEs on Apple M1 (#258)

**Parent Map:** [#253](https://github.com/jdestef90/inference-engine/issues/253) · **Ticket:** [#258](https://github.com/jdestef90/inference-engine/issues/258) · **Date:** 2026-12-25  
**Target Hardware:** Apple M1 (8-core GPU, 68.25 GB/s unified DRAM, ~3.35 GB/s sequential NVMe), 16 GiB unified memory, zero swap (`13.5 GiB` **Memory Ledger** ceiling).  
**Models Evaluated:** `Qwen4-35B-A3B` (`UD-IQ4_NL`, 256/top-8, 30 GDN + 10 full attn + `blk.40` **nextn MTP Head**), `Qwen3.6-35B-A3B` (`IQ4_XS`, 256/top-8, 30 GDN + 10 full attn), `Gemma-4-26B-A4B` (`IQ3_S`/`IQ4_NL`, 128/top-8, 30 pure attn), `Qwen3-Next-80B-A3B` (`IQ4_XS`, 512/top-10, 36 GDN + 12 full attn).

---

## Executive Summary & Go/No-Go Verdicts

External neural draft models failed on **Expert-Streamed** MoEs (`#243`: `0.44×–0.60×` on `Qwen3-Next-80B-A3B`), and `Qwen4-35B-A3B`'s embedded **nextn MTP Head** currently stalls at `0.977×` (`#241`: `5.58` vs `5.71 tok/s`) despite `71%–88%` greedy draft acceptance (`#240`). Direct inspection of `main` (`281e1f9`) alongside primary literature (**Prompt Lookup Decoding**, **SuffixDecoding**, `llama.cpp` `ngram-mod` / `common_ngram_cache`, **REST**, **Cascade**, **MoE-Spec**, **ReplaySSM**) reveals that **the current failure is NOT a fundamental verdict against small-M speculation on 26B–35B MoEs—it is caused by five specific implementation bottlenecks on `main`, whereas on 80B `512/top-10` (`Qwen3-Next`) the physical NVMe wall genuinely kills general speculation.**

### Master Go/No-Go Matrix (Post-Optimization Small-M Verify)

| Track | Target Model(s) | Extra RAM | Achievable `T(2)/T(1)` / `T(3)/T(1)` / `T(4)/T(1)` | Coding-Turn Speedup (Mixed → Heavy Edit) | Greenfield / Prose Speedup | Verdict |
|---|---|---:|---|---:|---:|---|
| **(a) Fix `nextn` MTP small-M verify** | `Qwen4-35B-A3B` | `0 MiB` (weights already bound; `+4 MiB` GDN input ring) | `1.32–1.42×` / `1.62–1.78×` / `1.95–2.18×` *(warm `h₁=0.93–0.97`)* | **`1.23×–1.42×`** (`7.2 → 8.8–10.2 tok/s`) | **`1.22×–1.42×`** *(agent `E=2.63`)* | **GO** (highest-ROI single-model win) |
| **(b1) Standalone zero-RAM suffix/n-gram lookup** | `Gemma-4-26B-A4B` | `< 8 MiB` host RAM | `1.30–1.40×` / `1.58–1.72×` / `1.85–2.05×` *(no GDN! `h₁=0.97`)* | **`1.15×–1.56×`** (`8.5 → 9.8–13.3 tok/s`) | `1.00×–1.03×` *(zero regression)* | **GO (Easiest First Target)** |
| **(b2) Standalone zero-RAM suffix/n-gram lookup** | `Qwen3.6-35B-A3B` | `< 8 MiB` host RAM + `4 MiB` GDN input ring | `1.30–1.40×` / `1.60–1.75×` / `1.92–2.12×` *(`h₁=0.965`)* | **`1.14×–1.52×`** (`9.9 → 11.3–15.0 tok/s`) | `1.00×–1.03×` *(zero regression)* | **CONDITIONAL GO** (needs 1-row `IQ4_XS` dense small-M GEMV + ReplaySSM rollback) |
| **(b3) Standalone zero-RAM suffix/n-gram lookup** | `Qwen3-Next-80B-A3B` | `< 8 MiB` host RAM + `6 MiB` GDN input ring | **`1.65–1.80×`** / **`2.30–2.55×`** / **`2.95–3.30×`** *(`h₁=0.87–0.90`)* | `1.02×–1.10×` *(only on long verbatim spans `p ≥ 12`)* | `1.00×` | **NO-GO** (22% cache residency NVMe wall kills `M > 1`) |
| **(c) Hybrid `nextn` MTP + zero-RAM suffix lookup** | `Qwen4-35B-A3B` | `< 8 MiB` host RAM + `4 MiB` GDN input ring | Same as (a); skips `blk.40` (`0 ms` draft) on suffix hits | **`1.38×–1.75×`** (`7.2 → 9.9–12.6 tok/s`) | **`1.35×–1.45×`** | **STRONG GO** (strictly dominates (a) and (b)) |

**Core strategic takeaway:**
1. **Small-M verify infrastructure (`M = 2..4`) is shared across all tracks**, and five concrete code bottlenecks on `main`—notably **full-trunk rollback replay on GDN rejection** (`qwen4exp_metal_runner.cpp:1999`, `qwen3next_speculate.cpp:107`), **CPU `blk.40` `nextn` execution run twice per accepted token**, **non-deduplicated `M`-loop MoE GEMV**, **4-row `IQ4_XS` dense small-M GEMV**, and **draft-token Expert Cache eviction pollution**—account for virtually all of `#241`'s shortfall.
2. **Zero-RAM prompt/suffix lookup has asymmetric downside protection:** unlike neural drafters, unmatched steps cost `< 50 µs` on CPU and execute at `K = 0` (`M = 1`) with **zero wasted verification and zero Expert Cache pollution**. Its speedup is bounded by the weighted harmonic mean of coverage `c` and hit-step efficiency `E_hit(K) / (T(K+1)/T(1))`.
3. **Architecture splits the 4 MoEs cleanly into two tiers:**
   - **High-residency tier (`Gemma-4-26B` 82% resident / `Qwen3.6` 54% / `Qwen4` 33% → `93%–97%` warm hit):** `T(3)/T(1) ≈ 1.60–1.78×` is physically achievable; both `nextn` MTP and zero-RAM suffix lookup clear break-even comfortably. `Gemma-4-26B-A4B` is the cleanest first target for standalone suffix lookup because it has **no GDN layers** (zero rollback replay, pure **KV Page** trim) and `97%` cache residency.
   - **Low-residency tier (`Qwen3-Next-80B` 22% resident, `512/top-10` → `87%–90%` warm hit):** Expert-union widening forces `+90` to `+325` extra NVMe loads per verify step even with perfect kernels (`T(2)/T(1) ≥ 1.65×`, `T(3)/T(1) ≥ 2.30×`), making lossless speculation a **NO-GO** outside rare verbatim-copy bursts.

---

## 1. Zero-RAM Prompt-Lookup / Suffix-Tree / N-Gram Speculation on Agentic Coding Turns

### 1.1 Primary Literature & Upstream Implementations

| Method / Engine | Primary Source | Data Structure & RAM Cost | Draft Overhead | Reported Acceptance / Mean Accepted Tokens (`E`) | Reported Speedup (Dense GPU Baseline) | Relevance to 16 GiB M1 MoEs |
|---|---|---|---|---|---|---|
| **Prompt Lookup Decoding (PLD)** | Saxena (`github.com/apoorvumang/prompt-lookup-decoding`); HF `transformers` (`prompt_lookup_num_tokens`); vLLM `[ngram]` | Backward scan / n-gram match over prompt tokens; `~0 MiB` extra RAM | `< 0.1 ms` CPU | **`E ≈ 3.2`** on SWE-bench (SuffixDecoding Table); `60%–80%+` on verbatim code/summarization spans | `2.0×–2.5×` (up to `4×` on pure copy) | Simple baseline; misses cross-turn session history unless extended to prior turns |
| **SuffixDecoding** | Oliaro et al., *NeurIPS Spotlight*, [arXiv:2411.04975](https://arxiv.org/abs/2411.04975); Snowflake Arctic Inference / vLLM | Dual CPU **suffix trees** (per-request prompt + cross-turn session output history); adaptive `MAX_SPEC = α · p` (`p` = matched suffix length); `< 8 MiB` for 64K session | `< 0.1 ms` CPU | **`E = 7.8`** mean accepted tokens/step on **SWE-bench** (vs `3.2` for PLD) using tree verify; strong gains on AgenticSQL & multi-step refinement | `2.5×` mean on SWE-bench; up to **`4.5×–5.3×`** on repetitive agentic loops; `1.9×–2.8×` faster than Token Recycling / EAGLE-2/3 on SWE-bench | **Best algorithmic template** for multi-turn **Warm Prefix Turns**; MUST replace wide tree verify (`M = 16..64`) with **linear chain `K = 1..4`** on Expert-Streamed MoEs to avoid expert-union blowup |
| **`llama.cpp` `ngram-mod` & `common_ngram_cache`** | `ggml-org/llama.cpp` PR [#19164](https://github.com/ggml-org/llama.cpp/pull/19164) (`spec: add ngram-mod`), `common/speculative.cpp`, `common/ngram-cache.cpp` (`ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`) | Host-RAM LCG rolling-hash n-gram pool (`0 MiB` VRAM, `< 2–16 MiB` host RAM); configurable `n_match`, `draft_min`, `draft_max`, `min_hits` | `< 0.05 ms` CPU | **`70%–90%+`** on iterative code refactoring / boilerplate / structured templates; **`< 15%`** (rarely triggers) on creative / greenfield text | Multi-fold on iterative code edits; flat (`~1.0×`) or slight regression if `draft_max` too large on low-overlap turns | **Lowest-complexity C++ reference**; directly maps onto `m1infer`'s `AdaptiveDraftController` (`src/core/spec_policy.cpp`) |
| **REST (Retrieval-Based Speculative Decoding)** | He et al., *NAACL 2024*, [arXiv:2311.08252](https://arxiv.org/abs/2311.08252); `github.com/FasterDecoding/REST` | Pre-built static suffix-array datastore (e.g., The Stack code corpus: **10–30 GB disk** + RAM index) + Trie verification | `~1–5 ms` CPU/disk | `~2.0–2.5` accepted tokens/step on HumanEval | `1.62×–2.36×` on dense 7B–13B HumanEval | **Poor fit for 16 GiB M1:** static corpus adds GBs of disk/RAM and competes for NVMe IOPS with Expert Streaming; session-local suffix tree has higher hit specificity for the user's open repo |

### 1.2 Coverage vs. Hit Acceptance on Real Agentic Coding Turns

A critical mistake when reading dense-GPU papers is conflating **mean accepted tokens on SWE-bench (`E = 3.2–7.8`)** with what happens on a small-M (`M ≤ 5`) MoE verifier. Two quantities govern real coding-agent turns:

1. **Trigger coverage (`c`):** the fraction of generated output tokens where the trailing `n`-gram (`n = 3..6`) matches a span in the prompt (system prompt, tool schemas, read files, error traces) or prior session turns (held across **Warm Prefix Turns**).
2. **Conditional accepted length (`E_hit(K)`):** tokens emitted per step (`1 + E[accepted]`, range `1 .. K+1`) *only on steps where a match fires*.

Because unmatched steps execute at `K = 0` (`M = 1`) with **zero draft GPU work and zero expert-union widening** (`< 0.05 ms` hash lookup), the exact end-to-end throughput speedup over `M = 1` decode is the **weighted harmonic mean**:

$$\text{Speedup}(c, K) = \frac{1}{(1 - c) + c \cdot \frac{T(K+1)/T(1)}{E_{\text{hit}}(K)}}$$

**Crucial break-even condition per triggered step:** a triggered draft of length `K` is net-positive *if and only if* `E_hit(K) > T(K+1) / T(1)`. Any step where the lookup fails to find a match with confidence above that threshold stays at `K = 0` and suffers **0% slowdown**.

#### Realistic Coding-Turn Archetypes (Linear Chain `K = 2..4`, `n_match ≥ 3..6`)

| Coding-Turn Archetype | Dominant Repeated Material | Realistic Coverage `c` | Conditional `E_hit` at `K=2` (`M=3`) | Conditional `E_hit` at `K=3` (`M=4`) | Conditional `E_hit` at `K=4` (`M=5`) |
|---|---|---:|---:|---:|---:|
| **1. Greenfield synthesis / explanation** | Occasional symbol names, C++/Python keywords | `10%–15%` | `2.1–2.3` | `2.4–2.7` | `2.6–3.0` |
| **2. Mixed agentic turn** (reasoning + tool calls + small targeted patch) | Tool JSON schemas, file paths, function signatures, stack traces, prior-turn symbols | `30%–45%` | `2.5–2.7` | `3.0–3.3` | `3.4–3.8` |
| **3. Heavy edit / refactor / whole-function rewrite / multi-turn diff** | Unchanged surrounding code lines, struct fields, imports, repeated boilerplate across turns | `60%–80%` | `2.7–2.9` | `3.5–3.8` | **`4.1–4.5`** |

*(Note: SuffixDecoding's `E = 7.8` on SWE-bench comes from Archetype 3 with adaptive `K` up to 32–64 tokens via tree verification. Capping `K ≤ 4` for small-M MoE verify caps `E_hit ≤ 5.0`, which is why adaptive `K(p)` scaled to matched suffix length `p`—e.g. `p = 3..4 → K=2`, `p = 5..7 → K=3`, `p ≥ 8 → K=4`—is essential.)*

#### Practical Coding-Agent Gotcha: JSON Tool-Call Escaping Breaks Raw BPE Matching
Observed in `llama.cpp` n-gram benchmarks and critical for tool-using coding agents: when an agent reads a source file (raw `\n` and `"`) and then emits an edit inside a JSON tool call (`{"old_str": "foo\nbar", "new_str": "..."}`), JSON escaping converts `\n` → `\\n` and `"` → `\"`, shifting BPE token boundaries across line breaks.
- **Mitigation (still `< 2 MiB` RAM):** (a) cross-turn suffix history already contains prior JSON-escaped tool calls verbatim; (b) for raw file blocks in the prompt, either keep `n_match = 3..4` to match intra-line symbol/expression runs between `\n` boundaries, or optionally index a lightweight JSON-escaped shadow token sequence of the last ~4K–8K tokens of tool-read file outputs (`< 1 MiB` RAM).

---

## 2. MoE Expert-Union Physics on 16 GiB Apple M1

### 2.1 Primary Literature on the MoE Verification Cliff
Recent MoE speculative decoding literature directly explains why dense-LLM verification intuition breaks on sparse MoEs:
- **Cascade** (Saxena et al., [arXiv:2506.20675](https://arxiv.org/abs/2506.20675)): Demonstrates that verifying `K` draft tokens loads the **union of routed experts** across all `M = K+1` tokens, inflating per-step memory movement by `2×–3×` and causing **up to `1.5×` end-to-end slowdowns** under static speculation. Solves this via a lightweight **speculation utility** metric (`token gain / verification cost`) that dynamically tunes `K` or disables speculation (`K = 0`) when utility `< 1`.
- **MoE-Spec** (McDanel et al., [arXiv:2602.16052](https://arxiv.org/abs/2602.16052)): Evaluates **Qwen3-30B-A3B**, OLMoE, and Mixtral; shows that unconstrained expert unions quickly saturate memory bandwidth as `M` grows, and proposes **training-free verification-time expert budgeting** (pooling routing probabilities across draft tokens and capping active experts per layer at budget `B`, gaining `10%–30%` throughput at matched quality, or `15%–45%` at ≥90% quality). *Note: budget-capping breaks bitwise greedy parity and belongs under `#253`'s controlled-approximation track alongside MoE `top_k` pruning.*
- **SpecMoEOff** ([arXiv:2508.21706](https://arxiv.org/abs/2508.21706)) & **SP-MoE** ([arXiv:2510.10302](https://arxiv.org/abs/2510.10302)): Analyze offloaded/streamed MoEs where expert-union misses hit PCIe/storage instead of HBM, showing that un-overlapped miss amplification dominates latency unless speculative routing prefetches or hides I/O behind cached compute.

### 2.2 Empirical Proof from `m1infer`'s Own `#240` Measurements: Zipfian Tail Amplification

`docs/benchmarks/qwen4exp-nextn-budget-gate.md` (`#240`, Table 3) gives us exact ground-truth measurements on real `Qwen4-35B-A3B` (`256` experts / `top-8`, `3,373` Expert Cache slots = `32.9%` residency, cold-started 12-step window):

| Batch `M` (`K`) | Distinct Experts/Layer `U(M)` | `U(M)/U(1)` | Δ New Distinct Experts (40L) | Cache Misses/Step | Δ New Misses/Step | **Marginal Miss Rate on New Experts** | Overall Hit Rate | Evictions (12 steps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M=1` (`K=0`) | `8.00` | `1.00×` | — | `36.25` | — | `11.33%` *(baseline)* | `88.67%` | `435` (`1.00×`) |
| `M=2` (`K=1`) | `12.62` | `1.58×` | `+184.8` | `81.67` | **`+45.42`** (+125%) | **`24.58%` (`2.17×` base!)** | `83.83%` | `980` (`2.25×`) |
| `M=3` (`K=2`) | `17.15` | `2.14×` | `+181.2` | `143.67` | **`+62.00`** (+296% cum.) | **`34.22%` (`3.02×` base!)** | `79.05%` | `1,724` (`3.96×`) |

**Why misses grew `3.96×` while distinct experts grew only `2.14×` — Two Compounding Mechanisms:**
1. **Zipfian Hot-Head / Cold-Tail Skew:** The `29%–37%` of experts *shared* across consecutive tokens (`8 + 8 - 12.62 = 3.38` experts/layer at `M=2`) are overwhelmingly the **hottest head experts**, which are already resident in the **Expert Cache**. The *incremental* experts added by tokens `t = 1..K` (`+4.62/layer` at `M=2`, `+4.53/layer` at `M=3`) sample disproportionately from the **cold long tail**, producing a **`2.2×–3.0×` higher marginal miss rate** than `M = 1`.
2. **Speculative Eviction Thrashing:** On `main`, every `M > 1` verify token runs through `cache.lookup()` / `cache.insert()`, admitting cold-tail experts—**including experts from rejected draft tokens**—into the bounded **Expert Cache**, which evicts warm head experts (`435 → 1,724` evictions = `3.96×` churn) and actively drags down `h₁`!
   - **Mandatory Architectural Fix:** For speculative verify (`M > 1`), route misses exclusively touched by draft positions `t = 1..K` through the **Prefill Staging Ring** (**no-admit** into **Expert Cache**), or defer `cache.insert()` until after verification for accepted tokens only. This mirrors Mode-A prefill's scan-resistance (`#222`, `qwen4-bucket.md`) and eliminates cache pollution from rejected drafts.

### 2.3 Cross-Model Expert-Union & NVMe Physics (All 4 Supported MoEs)

Using exact measured geometries, slot sizes, **Expert Cache** capacities, and steady-state warm hit rates from `moe-m1-gemv-isolation.md` (`#226`), `moe-m1-gemv-opt.md` (`#227`), `cross-engine-matrix-2026-12-24.md` (`#219`), and the `#208`–`#211` bucket reports:

| Model | Layers (GDN / Attn) | `E / top_k` | Slot Size | Total Expert Weights | Est. Cache Residency | Warm `M=1` Hit Rate (`h₁`) | Warm `M=1` Decode | `M=1` Misses / Step (MB NVMe) | `U(2)` / `U(3)` / `U(4)` (est. distinct/L) | Est. Warm NVMe Misses `M=2 / 3 / 4` (MB/step) |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|
| **`Gemma-4-26B-A4B`** | 30 (0 / 30) | `128 / 8` | `2.69 MiB` | `10.1 GiB` | **`~82%`** | **`96%–97%`** | `~8.5 tok/s` (`118 ms`) | `~7.2` (`19 MiB`) | `12.4 / 16.5 / 20.3` | `16 (43) / 27 (73) / 39 (105)` |
| **`Qwen3.6-35B-A3B`** | 40 (30 / 10) | `256 / 8` | `1.59 MiB` | `15.9 GiB` | **`~54%`** | **`96.5%–97%`** | `9.90 tok/s` (`101 ms`) | `~11.2` (`18 MiB`) | `12.6 / 17.2 / 21.3` | `25 (40) / 42 (67) / 61 (97)` |
| **`Qwen4-35B-A3B`** | 40 (30 / 10) | `256 / 8` | `1.69 MiB` | `16.9 GiB` | **`~33%`** | **`91%–97%`** *(93% typ)* | `7.2–8.0 tok/s` (`125–139 ms`) | `~22.4` (`38 MiB`) | `12.6 / 17.2 / 21.3` *(meas. #240)* | `48 (81) / 80 (135) / 116 (196)` |
| **`Qwen3-Next-80B-A3B`** | 48 (36 / 12) | `512 / 10` | `1.59 MiB` | `38.3 GiB` | **`~22%`** | **`87%–90%`** | `~6.0–6.5 tok/s` (`155 ms`) | **`~54`** (`86 MiB`) | **`17.8 / 25.0 / 31.8`** | **`143 (228) / 256 (407) / 380 (604)`** |

**What this table proves physically:**
- On M1's `~3.35 GB/s` sequential NVMe (`~1.8–2.5 GB/s` effective random expert `pread` per `qwen3next-bucket.md`), loading `40–73 MiB` (`Gemma-4-26B` / `Qwen3.6` at `M=2..3`) costs only **`~18–32 ms`**—and half of that can be hidden behind cached-expert Wave 1!
- On `Qwen3-Next-80B-A3B`, loading `228 MiB` (`M=2`) to `604 MiB` (`M=4`)—and **`~810 MiB` at `M=5`**, directly explaining `#243`'s measured `434–910 ms/round` verify time!—hits a hard **`~95 ms` (`M=2`) / `~165 ms` (`M=3`) / `~245 ms` (`M=4`)** NVMe floor on top of compute, making `T(M)/T(1)` physically impossible to push below `1.65× / 2.30× / 2.95×` without dropping experts (`MoE-Spec`).

---

## 3. Codebase Audit of `main` (`281e1f9`) & Physically Achievable `T(M)/T(1)` on M1

### 3.1 What Already Landed vs. Five Remaining Bottlenecks Found in `src/`

Contrary to the older `#240` snapshot (before `#241` landed), `main` (`281e1f9`) **already implements** three of `#240`'s prerequisites:
- `src/metal/moe_kernels.mm:337` (`if (num_tokens <= 4u && !force_prefill)`) keeps `M = 1..4` off the `M = 64` tiled gather-GEMM prefill path.
- `src/metal/gated_delta_net.mm:206` (`if (n_tokens <= 4u)`) runs the sequential FP32 `gdn_chunk_scan` kernel, keeping `s_reg[32]` in registers across all `M ≤ 4` tokens (reading/writing the `2 MiB/layer` SSM state matrix **only once**!).
- `src/core/qwen4exp_ssm.cpp:360` and `src/core/qwen4exp_metal_runner.cpp:1478` keep `defer_ffn_commit` active for `M ≤ 4`.

**So why did `#241` still stall at `0.977×` (`5.58` vs `5.71 tok/s`) with `87.93%` acceptance, and why did `#243` collapse to `0.44×–0.60×`?** Direct source inspection pinpoints **five remaining bottlenecks**:

| # | Bottleneck (Exact Location on `main`) | Measured / Quantified Cost | Fix & Expected Recovery |
|---|---|---|---|
| **1** | **Full-trunk GDN/PLE rollback replay on every rejection:** `qwen4exp_metal_runner.cpp:1994-2003` (`eval_chunk_only_f32`) and `qwen3next_speculate.cpp:100-115, 265-280` (`forward_verify_batch`) restore the pre-verify `GdnRollbackSnapshot` and **re-run all 40–48 trunk layers (including MoE FFN, full attention, HC, PLE)** over the `accepted + 1` prefix! In `#243`, `rollback_ms` alone burned **`2,516–2,939 ms`** (~15–20% of total verify time). | **`+180–350 ms`** per rejected round (`+25–75 ms/step` amortized) | **ReplaySSM-style GDN-input caching** ([arXiv:2610.13778](https://arxiv.org/abs/2610.13778)): during `M ≤ 4` verify, save each SSM layer's `conv_out` + `(alpha, beta)` inputs (only `4 × (qkv_dim + 2·n_v_heads) × 4 B ≈ 120–160 KiB/layer` → **`3.6–5.7 MiB` total**!). On rejection, restore pre-verify `(conv_state, ssm_state)` and replay **ONLY `gdn_conv1d_silu` + `gdn_chunk_scan`** for `accepted + 1` tokens in one command buffer. Rollback drops from `180–350 ms` → **`< 3 ms`**! *(Zero MoE/attention/dense replay; bitwise exact!)* |
| **2** | **`Qwen4` `blk.40` `nextn` body still runs on CPU—and runs TWICE per accepted token:** `qwen4exp_metal_runner.cpp:1948` (`forward_streams_cpu`, `18.4 ms/tok`) runs `K` times in Step 1, and `qwen4exp_metal_runner.cpp:2017-2026` calls `forward_streams_cpu` AGAIN for `i = 1..accepted` in Step 5 to realign `mtp_state` KV! Plus `run_output_head_batch` (`1711`) unconditionally evaluates all `M` LM-head rows instead of lazy early exit. | **`~79 ms/step`** at `K=2` (`88%` accept) on `Qwen4`! | Port `blk.40` (`nextn` body) to Metal (reusing `Qwen4ExpFullAttentionLayer`, `HyperConnection`, `MoEKernels`: **`~4.5 ms/tok`** vs `18.4 ms` CPU) + keep Step 1's `mtp_state` KV for accepted tokens (only running 1 realign step if `accepted == K` for the bonus token). Cuts draft+realign from **`~79 ms → ~19 ms`** (**`-60 ms/step`**!). |
| **3** | **Non-deduplicated `M`-loop MoE GEMV + 4-row `IQ4_XS` dense small-M GEMV:** `moe_kernels.mm:356-387` loops `for (t = 0; t < num_tokens; ++t)`, invoking `moe_gate_up_gemv` and `moe_down_reduce_gemv` `M` separate times—**re-reading every shared expert from DRAM `M` times** (`16 / 24 / 32` expert reads instead of `12.6 / 17.2 / 21.3`!). Simultaneously, `docs/benchmarks/small-m-gemv-budget.md` (`#194`) proved `shaders/15_gemv_batch.metal` still routes `IQ4_XS` through the 4-row mapping, giving **`0.84×–0.98×` per-token speedup** (ZERO dense weight amortization at `M = 2..5`), whereas `#194`'s 1-row mapping lifted `Q4_K` from `1.05× → 1.37× / 1.66× / 1.86×` (`M=2,3,4`)! | MoE compute scales **`2.0× / 3.0× / 4.0×`** instead of **`1.65× / 2.30× / 2.95×`**; `IQ4_XS` dense projections scale **`2.1×–2.4×`** at `M=2` instead of **`~1.45×`**! | (a) **Unique-expert deduplicated small-M MoE GEMV (`M ≤ 4`):** host builds compact `(unique_expert_id, token_mask_4b)` list (at most `32–40` entries/layer); kernel loads each unique expert's weights **once** and dots against its `1..M` active token rows (using 1-row/simdgroup mapping so registers don't spill). (b) Apply `#194`'s **1-row-per-simdgroup small-M mapping** to `IQ4_XS` and `IQ4_NL` in `15_gemv_batch.metal`. |
| **4** | **`M ≥ 2` disables `decode_wave_split`, `hc->update_from_mix`, and `encode_linear_multi`:** `qwen35moe_runner.cpp:1290` & `gemma4moe_runner.cpp:1052` gate Wave-1 cached-expert overlap on `chunk_n == 1` (so at `M ≥ 2`, **all** experts stall behind NVMe `shared_event_.encode_wait`!); `qwen4exp_ssm.cpp:208,232,350` & `qwen4exp_metal_runner.cpp:1385,1465` disable `hc->update_from_mix` (recomputing HC norm+down+up 80×/step); `dense_kernels.mm:777` disables `encode_linear_multi` for `M ≠ 1`. | **`+15–35 ms/step`** exposed I/O + redundant HC/dispatch overhead | Extend `decode_wave_split` (Wave-1 cached experts overlapping NVMe miss loads) to `M ≤ 4`, extend `hc->update_from_mix` scratch to `M ≤ 4` rows, and keep `gpu_router` + `pending_warm_cmd_` pipelining active for `M ≤ 4`. |
| **5** | **Speculative draft tokens pollute the Expert Cache:** `qwen35moe_runner.cpp:1184`, `gemma4moe_runner.cpp:1012`, and `qwen4exp_metal_runner.cpp` admit cold-tail misses from speculative draft positions `t = 1..K` directly into the **Expert Cache**, causing `2.25×–3.96×` eviction churn (`#240`). | Drops warm `h₁` by `4–10` percentage points over time | Route misses exclusively requested by draft tokens `t = 1..K` to **Prefill Staging Ring** (`no-admit`), admitting into **Expert Cache** only for `t = 0` (guaranteed ground-truth token) or post-verify accepted tokens. |

### 3.2 Component-by-Component `T(M)/T(1)` Roofline Model on Apple M1

Anchoring to post-#227 measured `M = 1` stage breakdowns (`moe-m1-gemv-isolation.md`, `moe-m1-gemv-opt.md`, `small-m-gemv-budget.md`, `qwen4exp-decode-profile.md`):

- **Fixed per-step CB / host / gap overhead (`~18–23%` of `M=1`):** scales **`1.00×`** (nearly constant across `M = 1..4`).
- **Dense Attention + GDN + Shared Expert (`joined_attn` + `tail` ≈ `40%–52%` of `M=1`):**
  - `gdn_chunk_scan` (`M ≤ 4`) loads/stores `2 MiB/layer` SSM state **once** (`~1.0×` state bandwidth; linear ALU inside registers → `~1.15× / 1.30× / 1.45×` total).
  - Dense linear projections (`Q8_0` / 1-row `Q4_K`/`IQ4_NL`/`IQ4_XS` per `#194`'s ceiling of `116–191 GMAC/s`, where K-quants transition from bandwidth-bound to instruction-issue-bound around `M ≈ 1.6–1.8`): scale **`~1.35× (M=2) / ~1.65× (M=3) / ~1.95× (M=4) / ~2.25× (M=5)`**.
  - Lazy LM head (`run_output_head` with early exit or batched `M` rows on `Q6_K`/`Q8_0` at `~5 ms` for `M=1`): scales **`~1.4× / 1.8× / 2.2×`**.
  - Combined dense+SSM+attn+LM-head scaling: **`1.30–1.40× (M=2) / 1.60–1.75× (M=3) / 1.88–2.08× (M=4) / 2.15–2.40× (M=5)`**.
- **Deduplicated Small-M Routed MoE Compute (`~16%–22%` of `M=1`):**
  - Unique experts `U(M)` loaded once; shared experts (~30–37% overlap on `256/8` & `128/8`, ~20–25% on `512/10`) pay ~1.45× per extra token (issue-bound dequant ceiling from `#194`), non-shared experts pay `1.0×`:
  - `128/8` & `256/8`: **`~1.65× (M=2) / ~2.30× (M=3) / ~2.95× (M=4) / ~3.55× (M=5)`** (vs `2.0 / 3.0 / 4.0 / 5.0×` naive loop).
  - `512/10`: **`~1.82× (M=2) / ~2.60× (M=3) / ~3.35× (M=4) / ~4.05× (M=5)`**.
- **Exposed NVMe Expert-Miss `event_wait` (with Wave-1 overlap & no-admit draft misses):**
  - `Gemma-4-26B` (`h₁=0.97`, `82%` resident, `~8%` of `M=1`): grows `1.0× → ~1.9× → ~3.0× → ~4.1×`.
  - `Qwen3.6-35B` (`h₁=0.965`, `54%` resident, `~10%` of `M=1`): grows `1.0× → ~1.9× → ~3.1× → ~4.3×`.
  - `Qwen4-35B` (`h₁=0.93`, `33%` resident, `~15%` of `M=1`): grows `1.0× → ~2.0× → ~3.3× → ~4.6×` (cold `h₁=0.89`: steeper).
  - `Qwen3-Next-80B` (`h₁=0.88`, `22%` resident, **`~23%` of `M=1`**): grows `1.0× → ~2.6× → ~4.6× → ~6.8×`!

#### Resulting Physically Achievable `T(M)/T(1)` Curves on M1 (Warm Steady-State)

| Model | Warm `T(1)` | `T(2)/T(1)` (`K=1`) | `T(3)/T(1)` (`K=2`) | `T(4)/T(1)` (`K=3`) | `T(5)/T(1)` (`K=4`) | Primary Limiter at `M=3..4` |
|---|---:|---:|---:|---:|---:|---|
| **`Gemma-4-26B-A4B`** | `~118 ms` | **`1.30–1.40×`** | **`1.58–1.72×`** | **`1.85–2.05×`** | **`2.15–2.40×`** | IQ3_S/IQ4_NL dequant issue ceiling |
| **`Qwen3.6-35B-A3B`** | `~101 ms` | **`1.30–1.40×`** | **`1.60–1.75×`** | **`1.92–2.12×`** | **`2.25–2.50×`** | IQ4_XS dequant issue ceiling + mild NVMe |
| **`Qwen4-35B-A3B`** *(warm `h₁=0.93`)* | `~139 ms` | **`1.32–1.42×`** | **`1.62–1.78×`** | **`1.95–2.18×`** | **`2.30–2.60×`** | NVMe miss union + IQ4_NL/HC compute |
| **`Qwen4-35B-A3B`** *(cold-ish `h₁=0.89`)* | `~175 ms` | `1.45–1.55×` | `1.85–2.00×` | `2.25–2.45×` | `2.65–2.95×` | NVMe miss union (cold cache) |
| **`Qwen3-Next-80B-A3B`** *(warm `h₁=0.88`)* | `~155 ms` | **`1.65–1.80×`** | **`2.30–2.55×`** | **`2.95–3.30×`** | **`3.60–4.10×`** | **Hard NVMe wall** (`228–810 MiB/step`) |

---

## 4. Concrete Go/No-Go Math Across All Three Tracks

### Track (a): Fixing `Qwen4-35B-A3B` Embedded `nextn` MTP Small-M Verify — **GO**

Using `#240`'s real-prompt measured acceptance (`K=1`: `E = 1.710` code / `1.871` agent / `1.790` combined; `K=2`: `E = 2.267` code / `2.633` agent / `2.450` combined), Metal `blk.40` draft cost `~9.5 ms/tok` (`~19 ms` at `K=2` with KV reuse), and ReplaySSM GDN rollback (`~2 ms` amortized):

| Regime (`Qwen4-35B-A3B`) | `T(1)` | `K` (`M`) | `T_verify(M)` | Draft + Rollback | Total Step / `T(1)` | Code (`E=2.27` / `1.71`) | Combined (`E=2.45` / `1.79`) | Agent (`E=2.63` / `1.87`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Current `main` (`#241`, CPU `blk.40` + full replay)** | `175 ms` | `K=2` (`M=3`) | `~330 ms` | `~105 ms` | `2.49×` | `0.91×` | **`0.98×`** *(measured `0.977×`)* | `1.06×` |
| **Fixed Small-M + Metal `blk.40` (cold `h₁=0.89`)** | `175 ms` | `K=1` (`M=2`) | `263 ms` (`1.50×`) | `11 ms` | `1.56×` | `1.10×` | **`1.15×`** | `1.20×` |
| **Fixed Small-M + Metal `blk.40` (cold `h₁=0.89`)** | `175 ms` | **`K=2` (`M=3`)** | `333 ms` (`1.90×`) | `21 ms` | `2.02×` | **`1.12×`** | **`1.21×`** | **`1.30×`** |
| **Fixed Small-M + Metal `blk.40` (warm `h₁=0.93`)** | `139 ms` | `K=1` (`M=2`) | `190 ms` (`1.37×`) | `11 ms` | `1.45×` | `1.18×` | **`1.23×`** | `1.29×` |
| **Fixed Small-M + Metal `blk.40` (warm `h₁=0.93`)** | `139 ms` | **`K=2` (`M=3`)** | `236 ms` (`1.70×`) | `21 ms` | **`1.85×`** | **`1.23×`** (`8.8 tok/s`) | **`1.32×`** (`9.5 tok/s`) | **`1.42×`** (**`10.2 tok/s`**) |

- **Verdict: GO.** At `10.2 tok/s` warm agent decode (and `8.8–9.5 tok/s` code/combined), fixed `Qwen4-35B-A3B` **closes and beats `bmoe`'s 10 GiB matched-memory reference (`9.90 tok/s`)** with `0.00 MiB` swap growth and exact greedy parity.
- **Recommended `K` policy:** Default `K = 2` (`M = 3`), stepping down via `AdaptiveDraftController` to `K = 1` when rolling `Expert Cache` hit rate `< 0.88` or acceptance `< 0.65`, and `K = 0` below `0.80` hit rate or `0.50` acceptance (Cascade utility rule).

---

### Track (b): Standalone Zero-RAM Prompt/Suffix Lookup Across `Gemma-4-26B` / `Qwen3.6` / `Qwen3-Next`

Draft cost = **`0.05 ms` (effectively `0`)**, rollback cost = **`0 ms`** on `Gemma-4-26B` (pure KV trim) and **`< 3 ms`** on GDN models after ReplaySSM input caching. Using the exact weighted harmonic mean `1 / ((1 - c) + c · T_ratio(K) / E_hit(K))` with midpoint `T_ratio` values:

#### Required Break-Even `E_hit(K)` (Per Triggered Step)

| Model | Break-Even at `K=1` (`M=2`) | Break-Even at `K=2` (`M=3`) | Break-Even at `K=3` (`M=4`) | Break-Even at `K=4` (`M=5`) |
|---|---:|---:|---:|---:|
| **`Gemma-4-26B-A4B`** | `> 1.35` (`35%` accept) | `> 1.65` (`46%` sustained) | `> 1.95` (`52%` sustained) | `> 2.28` (`58%` sustained) |
| **`Qwen3.6-35B-A3B`** | `> 1.35` (`35%` accept) | `> 1.68` (`48%` sustained) | `> 2.02` (`55%` sustained) | `> 2.38` (`61%` sustained) |
| **`Qwen3-Next-80B-A3B`** | **`> 1.73`** (`73%` accept!) | **`> 2.43`** (`77%` sustained!) | **`> 3.13`** (`80%` sustained!) | **`> 3.85`** (`83%` sustained!) |

#### Projected End-to-End Speedup by Coding-Turn Archetype

| Model (Warm Baseline) | Archetype 1: Greenfield (`c=12%`, `K=2`) | Archetype 2: Mixed Agentic Coding (`c=35%–45%`, `K=3`, `E_hit=3.1`) | Archetype 3: Heavy File Edit / Refactor (`c=65%–75%`, `K=4`, `E_hit=4.3`) | Verdict |
|---|---:|---:|---:|---|
| **`Gemma-4-26B-A4B`** (`~8.5 tok/s`) | `1.03×` (zero regression) | **`1.15×–1.20×`** (`9.8–10.2 tok/s`) | **`1.45×–1.56×`** (**`12.3–13.3 tok/s`**) | **GO — Best First Standalone Target** (no GDN rollback, 82% cache residency) |
| **`Qwen3.6-35B-A3B`** (`9.90 tok/s`) | `1.03×` (zero regression) | **`1.14×–1.19×`** (`11.3–11.8 tok/s`) | **`1.42×–1.52×`** (**`14.1–15.0 tok/s`**) | **CONDITIONAL GO** (requires 1-row `IQ4_XS` small-M GEMV + ReplaySSM rollback) |
| **`Qwen3-Next-80B-A3B`** (`~6.2 tok/s`) | `1.00×` *(gated off)* | `1.02×` *(strict `p ≥ 8` only)* | `1.08×–1.12×` *(verbatim spans only)* | **NO-GO** (NVMe wall eats ~85% of lookup gain) |

*(Note: On Archetype 3 verbatim copy spans with `p ≥ 12` on `Gemma-4-26B` / `Qwen3.6`, allowing adaptive `K` up to `6–7` (`M = 7–8`, `T(8)/T(1) ≈ 3.1–3.4×`, `E_hit ≈ 6.8–7.2`) can push heavy-edit speedup further to **`1.60×–1.75×`**, provided `M ≤ 8` stays on the deduplicated GEMV kernel rather than falling off onto `M = 64` gather-GEMM.)*

---

### Track (c): Hybrid `nextn` MTP + Zero-RAM Suffix Lookup on `Qwen4-35B-A3B` — **STRONG GO**

Mirrors Snowflake's hybrid SuffixDecoding + EAGLE architecture ([arXiv:2411.04975](https://arxiv.org/abs/2411.04975)), with **zero extra GPU memory**:
- **Router rule per step (cost `< 0.05 ms`):**
  1. Query the session suffix/n-gram index (`prompt + prior Warm Prefix Turn outputs + current turn`).
  2. If a high-confidence match exists (`match_len p ≥ 4` and historical hit rate `> 0.75`): **bypass `blk.40` `nextn` completely (`0 ms` draft!)** and propose `K = clamp(floor(0.5 · p), 2, 4)` verbatim tokens.
  3. Otherwise: invoke **Metal `blk.40` `nextn` (`K = 2`)** (`~19 ms` draft, `E = 2.27–2.63`).
  4. On `nextn` KV alignment: only feed accepted tokens' streams through `blk.40` when switching back from a suffix streak (or lazily batch-prefill `blk.40` KV on demand in `< 4.5 ms/tok` on Metal).

| Coding-Turn Archetype (`Qwen4-35B-A3B`, warm `7.2 tok/s`) | `nextn` Only (Track a) | Suffix Lookup Only | **Hybrid `nextn` + Suffix (Track c)** | Projected Decode (`tok/s`) |
|---|---:|---:|---:|---:|
| **Archetype 1: Greenfield / Agent Plan** (`c = 15%`) | `1.32×–1.42×` | `1.03×` | **`1.35×–1.45×`** | **`9.7–10.4 tok/s`** |
| **Archetype 2: Mixed Agentic Coding** (`c = 40%`) | `1.23×–1.32×` | `1.12×–1.17×` | **`1.38×–1.52×`** | **`9.9–10.9 tok/s`** |
| **Archetype 3: Heavy File Edit / Refactor** (`c = 70%`) | `1.23×–1.32×` | `1.38×–1.48×` | **`1.55×–1.75×`** | **`11.2–12.6 tok/s`** |

**Why Hybrid dominates:** `nextn` provides the high floor (`1.3×+`) on novel reasoning/code synthesis where prompt lookup never triggers, while suffix lookup eliminates `blk.40`'s `19 ms` draft cost AND doubles draft depth (`K = 3..4` vs `K = 2`) on verbatim code/path/schema spans—turning `Qwen4-35B-A3B` into an `~10–12.5 tok/s` coding engine on 16 GiB M1.

---

## 5. Recommended Implementation Architecture & Spec Sequencing

1. **Shared Small-M Verify Substrate (benefits Tracks a, b, c identically):**
   - **Deduplicated Small-M MoE GEMV (`M = 2..4`, extensible to `M ≤ 8`):** build compact per-layer `(unique_expert_id, token_bitmask)` table on host (`≤ 40` entries); stream each unique expert once and dot against its active tokens (1-row/simdgroup mapping).
   - **1-Row `IQ4_XS` / `IQ4_NL` Dense Small-M GEMV:** port `#194`'s `Q4_K` 1-row mapping in `shaders/15_gemv_batch.metal` to `IQ4_XS` and `IQ4_NL` so `joined_attn` amortizes (`~1.35×–1.70×` per token instead of `0.84×–0.98×`).
   - **Wave-1 Cached Overlap + Draft No-Admit for `M ≤ 4`:** extend `decode_wave_split` in `qwen35moe_runner.cpp` and `gemma4moe_runner.cpp` to `M ≤ 4`; route draft-only (`t ≥ 1`) misses into the **Prefill Staging Ring** (`no-admit`) so rejected drafts never evict hot experts.
   - **ReplaySSM GDN-Input Rollback (`qwen4exp`, `qwen35moe`):** cache per-token `(conv_out, alpha, beta)` (`3.6–5.7 MiB` total) during `M ≤ 4` verify; on rejection, replay only `gdn_conv1d_silu` + `gdn_chunk_scan` for `accepted + 1` tokens (`< 3 ms` vs `180–350 ms`).
2. **Zero-RAM Session Suffix/N-Gram Drafter (`< 8 MiB` host RAM, zero Metal buffers):**
   - Implement a lightweight rolling-hash / suffix-index module (inspired by `llama.cpp` `ngram-mod` + SuffixDecoding's `K = α · p` adaptive depth) backed by the active **Prefix State** token history (automatically warmed across multi-turn **Warm Prefix Turns**).
   - Gate every candidate with a Cascade-style online utility guard inside `AdaptiveDraftController` (`src/core/spec_policy.cpp`), tracking empirical `(T_verify(M) / T(1))` vs `E_hit(M)` per `K` and automatically forcing `K = 0` whenever utility `< 1.05`.
3. **Recommended Rollout Order:**
   - **Step 1 (Fastest Proof of Value):** Shared Small-M MoE GEMV + draft no-admit + standalone suffix drafter on **`Gemma-4-26B-A4B`** (no GDN rollback needed; validates `T(M)/T(1) ≤ 1.40× / 1.72× / 2.05×` and coding-edit speedups immediately).
   - **Step 2 (Highest Overall Ceiling):** ReplaySSM GDN-input rollback + Metal `blk.40` `nextn` + `hc->update_from_mix` (`M ≤ 4`) + Hybrid suffix drafter on **`Qwen4-35B-A3B`** (unlocking `1.35×–1.75×` across all coding turns).
   - **Step 3 (If `Qwen3.6` is chosen as daily driver):** 1-row `IQ4_XS` dense small-M GEMV + ReplaySSM GDN rollback + standalone suffix drafter on **`Qwen3.6-35B-A3B`** (`1.14×–1.52×`).
   - **Explicit Cut:** Do **not** invest in lossless speculation for `Qwen3-Next-80B-A3B`. Any future `Qwen3-Next` speculative attempt would require controlled-approximation **MoE-Spec** expert budgeting (`arXiv:2602.16052`) paired with `#253`'s coding quality harness.

---

## 6. Primary Sources & Citations

### Codebase & Measured M1 Reports (`jdestef90/inference-engine`, commit `281e1f9`)
- `docs/benchmarks/qwen4exp-nextn-budget-gate.md` (`#240`): Real-weight `nextn` parity, `K=1..2` acceptance (`71%–87%`, `E=2.27–2.63`), `M=1..3` distinct-expert widening (`8.00 → 12.62 → 17.15`) and miss/eviction surge (`36.25 → 81.67 → 143.67`, `435 → 1,724` evictions).
- Issue `#241` closeout comment (`f8f6b12`) & `#243` closeout comment (`b393dd7`): Live `Qwen4` (`0.977×` at `87.93%` accept) and `Qwen3-Next` (`0.44×–0.60×`, `rollback_ms = 2.5–2.9 s`) Quiet-Run gates.
- `docs/benchmarks/small-m-gemv-budget.md` (`#194`): M1 `M=1..8` dense GEMV roofline (`Q4_K` 1-row `1.37× / 1.66× / 1.86×`, `Q8_0` `1.62× / 1.69× / 1.87×`, `IQ4_XS` 4-row `0.84× / 0.96× / 0.98×`, crossover at `M ≈ 1.6–1.8`).
- `docs/benchmarks/moe-m1-gemv-isolation.md` (`#226`) & `docs/benchmarks/moe-m1-gemv-opt.md` (`#227`): Post-optimization M1 MoE `M=1` GEMV timings (`0.399–0.689 ms/layer`) and per-layer decode stage breakdowns (`joined_attn` 31%–40%, `joined_moe` 16%–21%, `event_wait` 9%–23%).
- `docs/benchmarks/cross-engine-matrix-2026-12-24.md` (`#219`) & `docs/research/2026-12-23-{gemma26b,qwen36,qwen4,qwen3next}-bucket.md`: Warm decode speeds, Expert Cache hit rates, and slot/ring geometries across all 4 MoEs.
- Source inspection: `src/core/spec_policy.cpp`, `src/core/qwen4exp_nextn.cpp`, `src/core/qwen4exp_metal_runner.cpp` (`L1385–1488`, `L1711–2047`), `src/core/qwen4exp_ssm.cpp` (`L208–370`), `src/core/qwen3next_speculate.cpp` (`L100–115`, `L265–280`), `src/core/qwen35moe_runner.cpp` (`L1290`), `src/core/gemma4moe_runner.cpp` (`L701`, `L1052`), `src/core/gdn_rollback.cpp`, `src/metal/moe_kernels.mm` (`L337–388`), `src/metal/gated_delta_net.mm` (`L206–228`), `src/metal/dense_kernels.mm` (`L757–785`), `shaders/50_moe_gemm.metal`, `shaders/gated_delta_net.metal`.

### External Primary Research & Reference Engines
- **Prompt Lookup Decoding:** Apoorv Saxena, `https://github.com/apoorvumang/prompt-lookup-decoding` (and Hugging Face `transformers` `prompt_lookup_num_tokens` / vLLM `[ngram]`).
- **SuffixDecoding:** Gabriele Oliaro et al. (Snowflake AI Research & CMU), *"SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications"*, NeurIPS Spotlight, [arXiv:2411.04975](https://arxiv.org/abs/2411.04975).
- **`llama.cpp` n-gram lookup:** `ggml-org/llama.cpp` PR [#19164](https://github.com/ggml-org/llama.cpp/pull/19164) (`spec: add ngram-mod`), `common/speculative.cpp`, `common/ngram-cache.cpp`.
- **REST:** Zhenyu He et al., *"REST: Retrieval-Based Speculative Decoding"*, NAACL 2024, [arXiv:2311.08252](https://arxiv.org/abs/2311.08252).
- **Cascade:** Saxena et al., *"Utility-Driven Speculative Decoding for Mixture-of-Experts"*, [arXiv:2506.20675](https://arxiv.org/abs/2506.20675).
- **MoE-Spec:** Bradley McDanel et al., *"MoE-Spec: Expert Budgeting for Efficient Speculative Decoding"*, [arXiv:2602.16052](https://arxiv.org/abs/2602.16052).
- **SpecMoEOff / SP-MoE:** *"Accelerating Mixture-of-Experts Inference by Hiding Offloading Latency with Speculative Decoding"* ([arXiv:2508.21706](https://arxiv.org/abs/2508.21706)); *"SP-MoE: Speculative Decoding and Prefetching for Accelerating MoE-based Model Inference"* ([arXiv:2510.10302](https://arxiv.org/abs/2510.10302)).
- **ReplaySSM / STree (SSM Speculative Rollback):** Liou et al. (Princeton & NVIDIA), *"ReplaySSM: Cache SSM Inputs, Not State"*, [arXiv:2610.13778](https://arxiv.org/abs/2610.13778); *"STree: Speculative Tree Decoding for Hybrid State-Space Models"*, [arXiv:2505.14969](https://arxiv.org/abs/2505.14969).
