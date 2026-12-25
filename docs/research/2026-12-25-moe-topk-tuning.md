# Configurable and Dynamic MoE Active-Expert (`top_k`) Tuning

**Ticket:** #256 · **Parent Map:** #253 · **Prototype Target:** #263 · **Date:** 2026-12-25  
**Target Models (**Expert-Streamed**):** `Gemma-4-26B-A4B` (128/top-8), `Qwen3.6-35B-A3B` (256/top-8), `Qwen4-35B-A3B` (256/top-8), `Qwen3-Next-80B-A3B` (512/top-10)

---

## Executive Summary

1. **Lowering `top_k` for decode speed is high-leverage on M1 16 GB—if and only if weight renormalization is decoupled from expert selection.**
   - Naive post-selection renormalization ($\sum_{i=1}^{k_1} w_i = 1$ with $k_1 < k_{\text{train}}$) causes **renormalization-induced norm overshoot** (gain miscalibration), collapsing MMLU on our exact model `Qwen3.6-35B-A3B` by **−4.65 pts** at $k: 8 \to 4$ (Chen & Yao, `arXiv:2609.04575`).
   - **Decoupled Renormalization** (activating top-$k_1$ experts while normalizing by the softmax mass of a larger reference set top-$k_2$, where $k_2 = k_{\text{train}}$ matches Ebing & Glavaš's `token_alpha` in `arXiv:2612.13386` / SGLang PR #57122, and $k_2 = 2 k_{\text{train}}$ gives the best empirical recovery on Qwen3.6) slashes that `Qwen3.6-35B-A3B` MMLU drop from **−4.65 pts to −0.35 pts** with **zero retraining, zero calibration data, and zero extra compute**.
   - **Codebase-specific finding for `Gemma-4-26B-A4B`:** `Gemma4MoeRunner` applies `post_ffw_norm_2` (RMSNorm) directly to the MoE branch output before combining it with the parallel dense FFN branch (`src/core/gemma4moe_runner.cpp:671-676`). Because $\text{RMSNorm}(c \cdot y) \approx \text{RMSNorm}(y)$, Gemma-4 is structurally immune to global scalar norm overshoot and additionally cushioned by its always-on dense FFN branch. By contrast, `Qwen3.6-35B-A3B`, `Qwen3-Next-80B-A3B`, and `Qwen4-35B-A3B` inject MoE outputs directly into the residual / Hyper-Connection stream without a post-MoE RMSNorm, making decoupled renormalization **mandatory** on all three Qwen models.
2. **Dynamic per-token pruning (within `[k_min, k_max]`) outperforms static reduction on M1 single-user decode ($M = 1$).**
   - Because `m1infer` decode is $M = 1$, there is zero batch-padding waste: every skipped expert immediately eliminates both its `moe_gate_up_gemv`/`moe_down_reduce_gemv` compute AND its **Expert Cache** lookup / NVMe `pread`.
   - Recommend prototyping **two calibration-free dynamic rules** alongside static `top_k`:
     - **Relative cumulative mass (`top_p`)** over normalized top-$k_{\text{train}}$ probabilities (`tau_p = 0.80..0.90`, `k_min = 4`, decoupled norm).
     - **Ratio-to-top-1 gate (`beta`)** (`p_i >= beta * p_1`, `beta = 0.20..0.35`, `k_min = 4`, decoupled norm).
   - **Guardrails:** Keep full $k_{\text{train}}$ on the **first 2 and last 2 layers** (protects attention-sink **Super Experts**, `arXiv:2507.23279`, and final logit calibration) and keep full $k_{\text{train}}$ during **Cold Prefill** (or at least prompt instruction/template boundary tokens, `arXiv:2610.22454`), where Mode-A streaming saturates nearly all experts regardless of $k$.
3. **Increasing `top_k` above $k_{\text{train}}$ (e.g., `8 → 10..12`) is NOT a reliable single-turn quality upgrade on pretrained fixed-$k$ MoEs.**
   - Standard MoEs trained at fixed $k_{\text{train}}$ lack learned co-activation for larger expert subsets; naive $k' > k_{\text{train}}$ degrades perplexity and accuracy rapidly (*Elastic MoE*, `arXiv:2509.21892`; `llama.cpp` `--override-kv` experience). Even with `token_alpha` norm calibration (`arXiv:2612.13386`), $k' > k_{\text{train}}$ adds +25–50% routed GEMV compute and +30–60% **Expert Cache** misses while offering no consistent single-turn coding/reasoning gain. Expose $k > k_{\text{train}}$ only as an **opt-in experimental override** (capped at 16) for #263 verification, not as a "high-quality mode."
4. **Expected Apple M1 16 GB wall-clock impact:**
   - Cutting decode active experts by **30–37.5%** (e.g., `8 → 5`, `10 → 6..7`, or dynamic average `~5.2` on 8-expert models) reduces routed decode GEMV compute linearly by **30–37.5%** and reduces **Expert Cache** misses / NVMe reads **super-linearly by ~40–55%** (tail experts are disproportionately cold and pollute the SLRU/TinyLFU cache).
   - Grounded in our joined-CB attribution (`2026-12-23-joined-cb-decomposition.md`, `2026-12-23-qwen36-bucket.md`, `2026-12-23-gemma26b-bucket.md`, `2026-12-23-qwen3next-bucket.md`), this translates to an estimated **+20% to +35% end-to-end decode tok/s speedup** at typical multi-turn hit rates (0.75–0.92), potentially closing the remaining decode-floor gaps on `Qwen3.6-35B-A3B`, `Gemma-4-26B-A4B`, and `Qwen3-Next-80B-A3B`. Cold Prefill (Mode A) speedup is modest (**+0–10%**), while short **Warm Prefix Turns** (Mode B, $M \le 64$) gain **+15–28%**.

---

## 1. Current `m1infer` Routing & MoE Architecture Grounding

Every **Expert-Streamed** runner in `m1infer` currently routes strictly to the model's static `cfg_.top_k_experts` and hardcodes `renormalize = true` (normalizing over the selected `top_k` experts so $\sum_{i=1}^{k} w_i = 1$):

| Model | Runner | Layers | $E$ / $k_{\text{train}}$ | $d_{\text{model}}$ / $d_{\text{ff,exp}}$ | Always-On Branch | Post-MoE Norm before Residual | Current Router Path |
| --- | --- | ---: | :---: | :---: | --- | --- | --- |
| `Gemma-4-26B-A4B` | `Gemma4MoeRunner` | 30 | 128 / **8** | 2816 / 704 | Parallel dense GeGLU FFN (`post_ffw_norm_1`) | **Yes** (`post_ffw_norm_2` + `post_ffw_norm` + `layer_output_scale`) | GPU (`40_topk.metal` + `moe_router_finalize`) on decode $M=1$; CPU `compute_router_topk` on prefill; router logits scaled by $1/\sqrt{d_{\text{model}}}$; per-expert `down_scale` |
| `Qwen3.6-35B-A3B` | `Qwen35MoeRunner` | 40 | 256 / **8** | 2048 / 512 | Sigmoid-gated shared expert (`shared_ff=512`) | **No** (direct residual add) | GPU (`40_topk.metal` + `moe_router_finalize`) on decode/verify; CPU `compute_router_topk` on prefill |
| `Qwen4-35B-A3B` | `Qwen4ExpMetalRunner` | 41 trunk (30 SSM + 11 attn) | 256 / **8** | 2048 / 512 | Shared expert + **Per-Layer Embedding (PLE)** + **Hyper-Connection (HC)** | **No** (direct HC stream injection via `2*sigmoid(inject[s])`) | CPU `compute_router_topk(..., renormalize=true)` for both prefill and decode (`src/core/qwen4exp_metal_runner.cpp:1424-1427`) |
| `Qwen3-Next-80B-A3B` | `Qwen35MoeRunner` | 48 (36 GDN + 12 attn) | 512 / **10** | 2048 / 512 | Sigmoid-gated shared expert (`shared_ff=512`) | **No** (direct residual add) | Same as `Qwen3.6-35B-A3B` |

### Key Implementation Observations in Our Shaders & Runners

- **GPU Top-K already supports arbitrary $1 \le k \le 256$:** `shaders/40_topk.metal:12` (`topk_pass1` / `topk_pass2`) uses bitonic merge-sort in threadgroup memory and writes up to 256 descending `TopKCandidate` entries into `off_router_candidates_` (already sized for 256 candidates at `src/core/qwen35moe_runner.cpp:133`). Calling `encode_topk` with $k_{\text{ref}} = 16$ instead of $8$ costs virtually zero extra GPU time.
- **GPU Router Finalize (`shaders/50_moe_gemm.metal:39-77`):** `moe_router_finalize` runs on a single thread (`tid == 0`), loops over `candidates[0..p.top_k)` to compute softmax weights, resolves `slot_table[expert_id]`, and sets `miss_flag[0] = 1` if any selected expert has `slot.pool_id > 1u`. Extending `MoERouterParams` to carry `k_ref`, `k_min`, `k_max`, `top_p_thresh`, and `ratio_beta` lets **both decoupled renormalization and dynamic per-token pruning execute completely on the GPU** without breaking the zero-readback warm-decode fast path!
- **Prefill kernels already honor sentinel expert IDs (`>= num_experts`):**
  - `moe_count_and_bin` (`shaders/50_moe_gemm.metal:979, 1012`) skips any pair with `e >= p.num_experts`.
  - `moe_reduce_tokens` (`shaders/50_moe_gemm.metal:1232`) checks `if (topk_ids[pair_idx] >= p.num_experts) continue;`.
- **Decode GEMV kernels scale strictly linearly with `top_k`:**
  - `moe_gate_up_gemv` (`shaders/50_moe_gemm.metal:651-693`, dispatched at `src/metal/moe_kernels.mm:106`) launches grid `(ceil_div(d_ff_exp, 16), p.top_k, 1)`.
  - `moe_down_reduce_gemv` (`shaders/50_moe_gemm.metal:697-739`) loops `for (uint k_idx = 0; k_idx < p.top_k; ++k_idx)`.
  - Adding an early-out `if (topk_ids[k_idx] >= p.num_experts) return/continue;` makes sentinel-pruned slots skip all weight loads/dequant in GPU-autonomous warm decode, while Mode B host-split waves (`src/core/qwen35moe_runner.cpp:1133`, `kSmallDecodeMaxTopK = 32u`) already compact active cached/miss experts into variable-length `wave1`/`wave2` dispatches!

---

## 2. Mathematical & Empirical Analysis: Lowering `top_k` and Renormalization

### 2.1 Why Standard Renormalization Breaks When $k_1 < k_{\text{train}}$

Modern fine-grained MoE models—including Qwen3 (`arXiv:2505.09388`, `norm_topk_prob=True`), Qwen3.5/3.6, Qwen3-Next, and Gemma-4—train with softmax-then-renormalize routing over $k_{\text{train}}$ selected experts:
$$p_i = \frac{\exp(z_i)}{\sum_{e=1}^{E} \exp(z_e)}, \qquad w_i^{\text{train}} = \frac{p_i}{\sum_{j \in S_{k_{\text{train}}}} p_j}, \qquad y_{\text{MoE}}(x) = \sum_{i \in S_{k_{\text{train}}}} w_i^{\text{train}} E_i(x)$$

When inference activates a smaller subset $S_{k_1}$ ($|S_{k_1}| = k_1 < k_{\text{train}}$), there are three weighting regimes:

| Regime | Formula for $i \in S_{k_1}$ | Residual-Stream Norm Behavior | Empirical Result on Fine-Grained MoE |
| --- | --- | --- | --- |
| **1. Standard Renormalization** (current `m1infer` `renormalize=true` at $k_1$) | $w_i = \dfrac{p_i}{\sum_{j \in S_{k_1}} p_j}$ | **Overshoot / Gain Miscalibration:** Because $\sum_{S_{k_1}} p_j < \sum_{S_{k_{\text{train}}}} p_j$, every surviving weight is inflated by $1 / \alpha_{\text{token}} > 1$. When experts are partially aligned, $\|y_{\text{MoE}}\|$ exceeds the trained residual scale. | **Severe degradation:** On `Qwen3.6-35B-A3B` ($8 \to 4$), MMLU drops **−4.65 pts** (Chen & Yao, `arXiv:2609.04575`). Low-resource languages collapse due to smaller residual norms (Ebing & Glavaš, `arXiv:2612.13386`). |
| **2. Unnormalized Global Softmax** (`renormalize=false`, $k_2 = E$) | $w_i = p_i = \dfrac{\exp(z_i)}{\sum_{e=1}^{E} \exp(z_e)}$ | **Severe Undershoot:** Across $E = 256..512$ experts, $\sum_{S_{k_{\text{train}}}} p_j \ll 1$ (often $0.15\text{–}0.45$). Omitting renormalization shrinks the entire MoE branch by $2\text{–}6\times$ relative to training. | **Catastrophic collapse** on `norm_topk_prob=True` models (Chen & Yao, `arXiv:2609.04575`; verified in our own commit `0e290a4` fixing Qwen3.6 cold parity). |
| **3. Decoupled Renormalization** (`arXiv:2609.04575`, `arXiv:2612.13386`, SGLang PR #57122) | $w_i = \dfrac{p_i}{\sum_{j \in S_{k_2}} p_j}, \quad k_2 \ge k_{\text{train}}$ | **Gain-Preserving:** Decouples capacity ($k_1$) from output gain ($k_2$). At $k_2 = k_{\text{train}}$, every surviving expert receives the **exact weight it had during training** (missing experts are zeroed rather than redistributed). At $k_2 > k_{\text{train}}$ (e.g., $k_2 = 16$), slight additional damping compensates for reduced variance cancellation across fewer experts. | **Near-lossless at 50% compute cut:** On `Qwen3.6-35B-A3B` ($k_1 = 4, k_2 = 16$), MMLU drop shrinks from **−4.65 pts to −0.35 pts**; on `Qwen3.5-397B-A17B` ($10 \to 5$), only **−0.55 pts** (Chen & Yao, `arXiv:2609.04575`). |

**Algebraic Equivalence with SGLang's `token_alpha`:**  
Ebing & Glavaš (*Watch Your Norms*, EMNLP 2026, `arXiv:2612.13386`, Eq. 4) and SGLang PR #57122 (`--moe-topk-norm-calibration token_alpha`) rescale standard top-$r$ renormalized weights by $\alpha_{\text{token}} = (\sum_{i \in S_r} p_i) / (\sum_{j \in S_{k_{\text{train}}}} p_j)$:
$$\tilde{w}_i = \alpha_{\text{token}} \cdot \frac{p_i}{\sum_{m \in S_r} p_m} = \frac{\sum_{m \in S_r} p_m}{\sum_{j \in S_{k_{\text{train}}}} p_j} \cdot \frac{p_i}{\sum_{m \in S_r} p_m} = \frac{p_i}{\sum_{j \in S_{k_{\text{train}}}} p_j}$$
Thus `token_alpha` is **mathematically identical** to Decoupled Renormalization with $k_2 = k_{\text{train}}$—and in `moe_router_finalize` it requires **zero extra division**: simply compute `sum` over `0..k_ref` (where `k_ref = k_2`, defaulting to `k_train` or `2 * k_train`) instead of `0..k_active`, using `exp(candidates[k].logit - max_logit)` (the global softmax partition function cancels identically!).

### 2.2 Critical Architectural Nuance Across Our 4 Models

- **Qwen3.6-35B-A3B, Qwen3-Next-80B-A3B, Qwen4-35B-A3B:** All three add `off_moe_out_` directly into the residual / HC stream without a post-MoE RMSNorm (`qwen35moe_runner.cpp:467`, `qwen4exp_metal_runner.cpp:1466`). **Decoupled Renormalization ($k_2 = k_{\text{train}}$ and $k_2 = 2 k_{\text{train}}$) is essential** and must be benchmarked head-to-head against standard renormalization in #263.
- **Gemma-4-26B-A4B:** `Gemma4MoeRunner` runs `post_ffw_norm_2` (RMSNorm) directly on `off_moe_out_` before adding `off_shared_out_` (`src/core/gemma4moe_runner.cpp:671-676`). Because RMSNorm divides out any positive scalar factor $c$ (up to $\varepsilon = 10^{-6}$), standard renormalization vs. decoupled renormalization yields **identical post-norm MoE vectors** on Gemma-4! Instead, Gemma-4's sensitivity is governed purely by *which* experts are dropped (angle/subspace error), buffered heavily by its parallel dense GeGLU FFN branch.

### 2.3 Static Reduction vs. Dynamic Per-Token Pruning

| Strategy | Formulation | Calibration Needed? | Pros | Cons / Risks |
| --- | --- | :---: | --- | --- |
| **Static lower $k_1$ + Decoupled Norm** | Activate top-$k_1$ (`8→6`, `8→5`, `10→7`, `10→6`), normalize by top-$k_2$ (`k_train` or `2*k_train`) | None | Predictable speedup; zero threshold tuning; simplest shader/runner path. | Wastes experts on easy boilerplate tokens; under-provisions hard reasoning/ambiguous tokens. |
| **Dynamic Cumulative Mass (`top_p` within `top-k_train`)** | Sort top-$k_{\text{train}}$; let $q_i = p_{(i)} / \sum_{j=1}^{k_{\text{train}}} p_{(j)}$. Keep smallest $r \in [k_{\min}, k_{\max}]$ with $\sum_{i=1}^r q_i \ge \tau_p$ (e.g., $\tau_p \in [0.80, 0.90]$). Emit weights $p_{(i)} / \sum_{j=1}^{k_2} p_{(j)}$. | None | Adapts directly to router entropy: sharp "certain head" tokens (syntax, JSON, stopwords) drop to $k_{\min}=4$; uncertain reasoning tokens automatically expand up to $k_{\max}=k_{\text{train}}$ (*Harder Tasks Need More Experts*, `arXiv:2403.07652`; *Certain Head, Uncertain Tail*, `arXiv:2602.02443`). | Average active $k$ varies slightly across models depending on router temperature/sharpness (e.g., Gemma-4's $1/\sqrt{d}$ logit scaling vs Qwen3.6). |
| **Dynamic Ratio-to-Top-1 (`beta` gate)** | From *Not All Experts are Equal* (Lu et al., ACL 2024, `arXiv:2402.14800`): keep rank $i \le k_{\max}$ iff $i \le k_{\min}$ or $p_{(i)} \ge \beta \cdot p_{(1)}$ (equiv. $z_{(1)} - z_{(i)} \le -\ln \beta$, e.g., $\beta \in [0.20, 0.35]$). Emit decoupled weights. | None (if single global $\beta$; paper used per-layer median calibration) | Directly prunes low-contribution tail experts; trivial logit-difference check (`logits[0] - logits[k] <= delta`). | Slightly more sensitive to top-1 outlier spikes than cumulative mass (if top-1 is huge, $\beta \cdot p_{(1)}$ can prune rank 2–4 too aggressively unless $k_{\min} \ge 4$). |
| **Offline Spectral + Router Proxy (`ACE`)** | `arXiv:2609.05228`: offline Global Spectral Proxy (GSP) + Router-Conditioned Refinement (RCR) per expert; skip only when both agree; always keep top-1. | Calibration-free, but requires offline weight SVD/norm precomputation | +4.15 pts accuracy over naive 50% skipping on `Qwen3.6-35B-A3B`; up to 1.41× decode / 2.25× prefill speedup. | High implementation complexity (offline weight-pack metadata pass); defer unless simpler router-mass gates miss our quality bar in #263. |

**Key Trade-off for Coding & Multi-Sample Reasoning (*Certain Head, Uncertain Tail*, ICML 2026, `arXiv:2602.02443`):**  
Fine-grained MoE routers exhibit a high-confidence "certain head" (top 2–4 experts) governing deterministic/greedy accuracy and a flatter "uncertain tail" (ranks 5–8/10) governing multi-sample (`pass@n`) exploration diversity. Consequently:
- **Greedy / low-temperature coding turns** tolerate reducing average active $k$ by 30–40% remarkably well when paired with decoupled renormalization.
- **High-temperature sampling / Best-of-N** degrades faster if $k$ is statically crushed to 4; dynamic `top_p` routing with $k_{\max} = k_{\text{train}}$ naturally preserves the tail on uncertain decision tokens!

---

## 3. Layer-Wise, Phase-Wise, and Architectural Sensitivity

1. **U-Shaped Layer Sensitivity (Early & Final Layers vs. Middle Layers):**
   - **Early layers (`l < 2`)**: High fragility. Anchor token representations and frequently house **Super Experts** (*Unveiling Super Experts*, Su et al., `arXiv:2507.23279`): in `Qwen3-30B-A3B`, pruning just **3 out of 6,144 experts** destroys `down_proj` activation outliers that induce **attention sinks**, collapsing generation into repetition and breaking math reasoning. Keeping full $k_{\text{train}}$ on the first 2 layers (plus enforcing $k_{\min} \ge 4$ everywhere) completely eliminates any risk of skipping a top-ranked Super Expert.
   - **Middle layers (`2 <= l < L - 2`)**: Highest functional redundancy and lowest pruning sensitivity (*C-Prune*, *Alloc-MoE*, *Not All Experts are Equal* `arXiv:2402.14800`, *MAESTRO*). This is 87–92% of all layers (`36/40` on Qwen3.6, `44/48` on Qwen3-Next, `26/30` on Gemma-4-26B, `37/41` on Qwen4).
   - **Final layers (`l >= L - 2`)**: Moderate-to-high sensitivity for logit calibration, formatting, and structured tool-call syntax. Protecting the last 2 layers costs only ~5% of total routed compute while safeguarding output syntax.
2. **Prefill vs. Decode Sensitivity (*Where Prefill Expert Reduction Hurts MoE Models*, Wang et al., `arXiv:2610.22454`):**
   - Reducing experts during **prefill** concentrates F1/instruction-adherence loss on **~4% of prompt tokens**—specifically the **first 8–32 instruction tokens** (observed in DeepSeek-V2-Lite) and the **final 2–8 chat-template / turn-boundary tokens right before generation** (observed in `Qwen3-30B-A3B`). When halved blindly, models still locate the right fact but fail format/conciseness instructions.
   - Keeping full $k_{\text{train}}$ on prompt boundary tokens—or simply applying `top_k` pruning **to decode only by default** (with prefill pruning opt-in and boundary-protected)—avoids this failure mode completely. As Section 5 shows, Mode-A Cold Prefill on M1 barely benefits from lower `top_k` anyway!
3. **Shared Expert / Dense Branch Cushion:**
   - All four `m1infer` models have an always-on FFN path (`shexp` on Qwen3.6/Qwen4/Qwen3-Next; full dense GeGLU branch on Gemma-4-26B). Unlike pure-routed MoEs (Mixtral 8x7B, Qwen3-30B-A3B without shared expert), this always-on pathway maintains baseline syntax and residual stability even when routed experts drop from `8 → 4..5` or `10 → 6`.

---

## 4. What Happens When *Increasing* `top_k` Above $k_{\text{train}}$ (e.g., `8 → 10..12`)?

**Verdict: Do NOT ship as a "quality boost" mode; keep strictly opt-in / experimental.**

Primary literature and open-source engine reports are remarkably consistent:

1. **Standard Pretrained Fixed-$k$ MoEs Hit an Inference-Time Scaling Wall (*Elastic MoE*, `arXiv:2509.21892`):**
   - Intuitively, activating $k' > k_{\text{train}}$ engages more parameters per token. Empirically, on standard MoEs trained with fixed $k_{\text{train}}$, **performance degrades rapidly after only a slight increase in $k'$**.
   - **Root cause:** The router and experts were never co-trained to collaborate in larger overlapping sets; ranks $k_{\text{train}}+1, k_{\text{train}}+2, \dots$ inject low-probability off-distribution expert outputs that add interference noise to the residual stream. Achieving monotonic quality scaling at $k' = 2\text{–}3\times k_{\text{train}}$ requires specialized training (stochastic co-activation sampling + hierarchical router loss, as in EMoE).
2. **Open-Source `llama.cpp` Experience (`--override-kv <arch>.expert_used_count=int:K`):**
   - Community perplexity and benchmark sweeps across Mixtral, DeepSeek, and Qwen3 MoEs confirm that raising `expert_used_count` above the trained default generally **worsens or flattens perplexity and degrades coherence** unless the architecture was explicitly trained for elastic $k$.
3. **Norm Calibration Helps Prevent Crash, Not Create Quality (*Watch Your Norms*, `arXiv:2612.13386`; SGLang PR #57122):**
   - Applying `token_alpha` (normalizing by $S_{k_{\text{train}}}$ when $r > k_{\text{train}}$) actually makes $\alpha_{\text{token}} > 1$ (amplifying the MoE branch!), whereas standard renormalization ($\sum_{i=1}^r w_i = 1$) dilutes the top-$k_{\text{train}}$ experts by transferring probability mass to noisy tail experts. Neither reliably beats $k_{\text{train}}$ on single-turn accuracy.
4. **Where Varying $k$ *Does* Help — Multi-Sample Search Only (*Dynamic Experts Search*, `arXiv:2509.22572`; *RoE*, `arXiv:2509.17238`):**
   - Han et al. (`arXiv:2509.22572`) show that varying $k$ across parallel reasoning rollouts produces **complementary solution sets** (low Jaccard overlap across different $k$ values) useful for Best-of-N / verifier search—not higher single-pass accuracy from a fixed larger $k$.
5. **Severe M1 16 GB Cost Penalty:**
   - Increasing `8 → 12` (+50%) increases routed decode GEMV by **+50%** AND pushes **Expert Cache** misses up by **+55–80%** (the 9th–12th ranked experts are almost always cache misses, thrashing the SLRU probation segment and triggering extra NVMe `pread`s on every layer!). That would slash decode speed by **~35–45%** for zero or negative single-turn quality gain.

**Recommendation for #263:** Wire the scratch buffer sizing so `k_override` up to `min(16, n_experts)` is technically testable (1–2 quick sanity measurements at `8 → 10` and `8 → 12` to confirm the literature empirically on our models), then **do not expose or recommend $k > k_{\text{train}}$ as a user-facing quality feature** unless our own #263 measurements unexpectedly contradict `arXiv:2509.21892`.

---

## 5. Expected Apple M1 16 GB Wall-Clock Impact

### 5.1 Separating the Three Execution Regimes in `m1infer`

| Regime | Routed Compute Impact ($k: 8 \to 5$, −37.5%) | Expert Cache / NVMe I/O Impact ($k: 8 \to 5$) | Realistic End-to-End Speedup |
| --- | --- | --- | --- |
| **Decode (Mode B, $M = 1$)** | **−37.5% linear** in `moe_gate_up_gemv` & `moe_down_reduce_gemv` (`shaders/50_moe_gemm.metal:651-739`). Routed MoE is **58% (Qwen3.6), 62% (Gemma-4-26B), 73% (Qwen3-Next)** of the joined GPU span (`2026-12-23-joined-cb-decomposition.md`, `2026-12-23-qwen3next-bucket.md`). | **−40% to −55% super-linear miss reduction!** First-order linear drop is −37.5% (`8→5`) / −40% (`10→6`); second-order effect is larger because ranks 6–8 (or 7–10) are disproportionately cold in Zipfian routing and stop evicting hot top-1..4 experts from `ExpertCache` (SLRU/TinyLFU). Exposed I/O event wait is **32–38%** of decode wall time at 0.43–0.87 hit rates. | **+22% to +38% decode tok/s** (higher at lower cache hit rates / long context; ~+20–25% even at 0.92–0.96 hit rate where GPU GEMV dominates). |
| **Warm Prefix Turn (Mode B, $M = 8..64$)** | **−25% to −37.5%** fewer `(token, k)` pairs; prefill gather-GEMM tiles (`MOE_GEMM_BM = 64`) shrink whenever fewer distinct experts are touched. | At $M = 32, E = 256$: expected distinct experts drops from $\approx 163$ ($k=8$) to $\approx 120$ ($k=5$) (**−26% NVMe reads**). At $M = 16$: **−32% NVMe reads**. | **+15% to +28% TTFT reduction** on short multi-turn suffixes (if enabled on non-boundary prefill tokens). |
| **Cold Prefill (Mode A, $M \ge 256$)** | Modest: at $M = 512, E = 256$, average pairs/expert is $16 < 64$ (still 1 tile per expert in `moe_count_and_bin`, `50_moe_gemm.metal:992`). Only shrinks tile count when pairs/expert crosses multiples of 64 (e.g., `Gemma-4-26B` at $M=2048$: $128 \to 80$ pairs/expert, or $64$ at $k=4$). | **Near-zero NVMe I/O savings:** At $M = 512, E = 256$, even $k = 5$ touches $1 - (1 - 5/256)^{512} = 99.996\%$ of experts, and whole-layer `maybe_prefetch()` streams all uncached experts anyway. Exception: `Qwen3-Next` at $M=64..128$ could fall below the 401-slot ring cap. | **+0% to +10% Cold Prefill tok/s** (not worth risking `arXiv:2610.22454` prompt-boundary quality loss). |

### 5.2 Model-by-Model M1 Decode Projection (Conservative Steady-State Estimates)

Using our recorded decode baselines (`2026-12-23-*-bucket.md`) and assuming `~33%` average active-expert reduction (e.g., `8 → 5.3` or `10 → 6.5`, protecting first/last 2 layers):

| Model | Recorded Decode Baseline | Decode Floor | Estimated Routed + Miss-Wait Share of Decode | Projected Decode Gain at ~33% Avg Expert Cut | Projected Decode tok/s |
| --- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.6-35B-A3B` | 8.62 tok/s (0.92 hit) / 4.80 tok/s (0.75 hit) | 10.5 tok/s | ~65% (high hit) to ~80% (mid hit) | **+22% to +35%** | **~10.5–11.6 tok/s** (high hit) / ~6.3 tok/s (mid hit) |
| `Gemma-4-26B-A4B` | 7.45 tok/s (0.96 hit) / 6.64 tok/s (0.89 hit) | 8.5 tok/s | ~62% (high hit) to ~75% (mid hit) | **+20% to +30%** | **~8.9–9.7 tok/s** (high hit) / ~8.3 tok/s (mid hit) |
| `Qwen3-Next-80B-A3B` | 5.26 tok/s (0.87 hit) | 6.28 tok/s | ~75% to ~85% (512 experts, top-10, 48 layers) | **+28% to +42%** | **~6.7–7.5 tok/s** |
| `Qwen4-35B-A3B` | 6.33–8.07 tok/s (0.91 hit) | 7.8 tok/s | ~55% to ~70% (SSM + PLE + HC take larger share) | **+15% to +25%** | **~7.5–9.5 tok/s** |

*Caveat:* Decode baselines in the Dec 23 bucket docs predate the M=1 GEMV optimization on `Qwen3.6`/`Qwen3-Next` (`shaders/50_moe_gemm.metal:651-739`); #263 must measure fresh **Quiet Run** baselines on current `main` for every A/B delta.

---

## 6. Calibration-Free Parameter Design & Prototype Spec for #263

### 6.1 Clean, Calibration-Free Runtime Parameters

Expose a single `MoERoutingPolicy` struct (configured via CLI flags / runner options, defaulting to **off = exact model default** so parity and baseline behavior remain bitwise unchanged):

```cpp
enum class MoERenormMode : std::uint8_t {
    DecoupledTrainK,   // Default when pruning: normalize by sum of top-k_train (== SGLang token_alpha)
    DecoupledDoubleK,  // Normalize by sum of top-(2*k_train) (Chen & Yao arXiv:2609.04575 best Qwen3.6 MMLU)
    Standard,          // Renormalize over active k_1 (ablation control / Gemma-4 equivalent)
};

struct MoERoutingPolicy {
    std::uint32_t max_k = 0;            // 0 => cfg.top_k_experts (allow override down or up to 16)
    std::uint32_t min_k = 0;            // 0 => max_k (static mode); e.g. 4 for dynamic mode
    float top_p = 1.0f;                 // 1.0 => disabled; e.g. 0.80..0.90 cumulative mass within top-k_train
    float ratio_beta = 0.0f;            // 0.0 => disabled; e.g. 0.20..0.35 (keep p_i >= beta * p_1)
    MoERenormMode renorm = MoERenormMode::DecoupledTrainK;
    std::uint32_t protect_first_layers = 2; // Keep full k_train on [0, protect_first_layers)
    std::uint32_t protect_last_layers = 2;  // Keep full k_train on [n_layers - protect_last_layers, n_layers)
    bool decode_only = true;            // Keep full k_train during Cold/Warm Prefill by default
};
```

**Recommended CLI surface (for #263 prototype):**
- `--moe-top-k <K>` (static override, `1 <= K <= 16`; `0` = model default)
- `--moe-top-p <P>` (dynamic cumulative mass within `top_k_train`, e.g. `0.85`, paired with `--moe-min-k 4`)
- `--moe-ratio-beta <B>` (dynamic ratio-to-top-1 gate, e.g. `0.25`, paired with `--moe-min-k 4`)
- `--moe-renorm <decoupled-k|decoupled-2k|standard>` (default `decoupled-k`)
- `--moe-protect-edges <N>` (default `2`)
- `--moe-apply-prefill` (opt-in flag; default off to respect `arXiv:2610.22454` boundary protection)

### 6.2 Exact GPU / CPU Gating Math (Zero Calibration, <1 µs/Layer)

For a token at layer $l$:
1. If `(decode_only && is_prefill)` or `l < protect_first_layers` or `l >= n_layers - protect_last_layers`, use exact unmodified `k_train` and standard renormalization.
2. Otherwise, let $k_{\text{ref}}$ be:
   - `DecoupledTrainK`: $k_{\text{ref}} = \max(k_{\text{train}}, k_{\max})$
   - `DecoupledDoubleK`: $k_{\text{ref}} = \min(E, \max(2 \cdot k_{\text{train}}, k_{\max}))$
   - `Standard`: $k_{\text{ref}} = k_{\text{active}}$
3. Run `encode_topk` (GPU) or `partial_sort` (CPU) for $k_{\text{sort}} = \max(k_{\text{ref}}, k_{\max})$ descending candidates $(e_0, z_0), \dots, (e_{k_{\text{sort}}-1}, z_{k_{\text{sort}}-1})$.
4. Compute shifted unnormalized exponentials $u_i = \exp(z_i - z_0)$ for $i < k_{\text{sort}}$, and reference sums:
   $$Z_{\text{train}} = \sum_{j=0}^{k_{\text{train}}-1} u_j, \qquad Z_{\text{ref}} = \sum_{j=0}^{k_{\text{ref}}-1} u_j$$
5. Determine active count $r \in [k_{\min}, k_{\max}]$:
   - **Static:** $r = k_{\max}$.
   - **Dynamic `top_p`:** smallest $r \in [k_{\min}, k_{\max}]$ such that $\frac{1}{Z_{\text{train}}} \sum_{i=0}^{r-1} u_i \ge \tau_p$.
   - **Dynamic `beta`:** largest $r \in [k_{\min}, k_{\max}]$ such that $u_{r-1} \ge \beta \cdot u_0$ (since $u_0 = 1$, simply $u_{r-1} \ge \beta$, or equivalently $z_0 - z_{r-1} \le -\ln \beta$).
6. Assign weights:
   - For $i < r$: `topk_ids[i] = e_i`, `topk_weights[i] = u_i / Z_denom` (where $Z_{\text{denom}} = Z_{\text{ref}}$ for decoupled modes, or $\sum_{j=0}^{r-1} u_j$ for `Standard`), resolve `topk_slots[i]`, update `miss` only for $i < r$.
   - For $r \le i < k_{\max}$: `topk_ids[i] = 0xFFFFFFFFu`, `topk_weights[i] = 0.0f`, `topk_slots[i] = {kMoEInvalidPool, 0}` (skipped in `moe_gate_up_gemv`, `moe_down_reduce_gemv`, and Mode-B host `ExpertCache` lookup!).

**Implementation Footprint in `m1infer`:**
- `shaders/50_moe_gemm.metal`: extend `MoERouterParams` + `moe_router_finalize` (~25 lines), add 1-line sentinel guard `if (topk_ids[k_idx] >= p.num_experts) return/continue;` in `moe_gate_up_gemv` and `moe_down_reduce_gemv`.
- `src/core/expert_streamed.cpp`: generalize `compute_router_topk` with `MoERoutingPolicy` (~30 lines).
- `src/core/qwen35moe_runner.cpp`, `src/core/gemma4moe_runner.cpp`, `src/core/qwen4exp_metal_runner.cpp`: size scratch by `max(cfg_.top_k_experts, policy.max_k)`, pass policy per layer, skip sentinel IDs in Mode-B cache lookup/wave split, and log average active $k$ (`avg_active_k`) in the bench summary line!

### 6.3 Candidate Matrix & Quality Gate for Prototype Ticket #263

**Warning on Perplexity (Chen & Yao, `arXiv:2609.04575`):** Unlabeled text perplexity and downstream task accuracy peak at *different* $k_2$ values! Never accept or reject a `top_k` setting on WikiText PPL alone.

**Recommended #263 Experiment Matrix** (run first on `Qwen3.6-35B-A3B` and `Gemma-4-26B-A4B`, then confirm winner on `Qwen3-Next-80B-A3B`):
1. **Baseline:** `k = k_train` (8 or 10), standard renorm.
2. **Renorm ablation (verifies `arXiv:2609.04575` locally):** Static `8 → 5` (and `8 → 4`) with `standard` vs. `decoupled-k` (`k_2=8`) vs. `decoupled-2k` (`k_2=16`).
3. **Static sweep:** `8 → 6`, `8 → 5`, `8 → 4` (`10 → 8`, `10 → 7`, `10 → 6` on Qwen3-Next) with winning decoupled renorm + `protect_edges=2`.
4. **Dynamic sweep:**
   - `top_p ∈ {0.90, 0.85, 0.80}` with `k_min = 4, k_max = k_train`, `protect_edges = 2`, decoupled renorm.
   - `ratio_beta ∈ {0.20, 0.30}` with `k_min = 4, k_max = k_train`, `protect_edges = 2`, decoupled renorm.
5. **Increasing-$k$ sanity check:** Static `8 → 10` and `8 → 12` (both `standard` and `decoupled-k`) to verify empirical quality & latency impact on our models.

**Practical Coding/Agent Quality Gate for #263 (Pass Criteria to Earn a Spec):**
1. **Performance bar (Quiet Run median, $N \ge 3$):** **$\ge 15\%$ decode tok/s speedup** on at least two Expert-Streamed MoE models (reporting both `decode_tps`, `expert_cache_decode_hit`, NVMe miss count, and `avg_active_k`).
2. **Coding & Reasoning Accuracy Gate (automated, zero manual vibes):**
   - **Code synthesis / bug-fix suite (e.g., 20–30 deterministic Python/C++ unit-tested coding tasks from HumanEval+ / MBPP+ / repo-style diff edits, greedy):** **$\le 2\%$ absolute pass-rate regression** (zero catastrophic syntax/repetition failures).
   - **Multi-turn tool-call & strict-format compliance suite (15–20 multi-turn agent prompts requiring exact JSON tool schemas, patch formatting, and concise answers — directly probing `arXiv:2610.22454` failure modes):** **100% schema validity** and **0 format/repetition regressions**.
   - **Long-context / math sanity (e.g., 10–20 GSM8K / MATH-500 subset + 4k-token needle/code-trace prompts — directly probing `arXiv:2507.23279` attention-sink/Super-Expert health):** **$\le 3\%$ accuracy drop** and **0 repetition loops**.
3. **Default vs. Opt-In Decision Rule:**
   - **Promote to default (or named `--fast` profile):** Only if dynamic/static config passes all three quality gates at $\le 1\text{–}2\%$ regression AND delivers $\ge 15\%$ Quiet Run decode gain.
   - **Ship as opt-in CLI flag (`--moe-top-p` / `--moe-top-k`):** If it delivers $\ge 15\%$ speedup with minor ($\le 3\text{–}5\%$) coding/math trade-off.
   - **Reject:** If quality degrades noticeably on coding/tool-calling even at mild cuts (`8 → 6` / `top_p = 0.90`) or if Quiet Run decode speedup is $< 10\%$.

---

## 7. Primary Sources & Citations

1. **Chen, X. & Yao, H. (2026).** *Training-Free Halving of Activated Experts in Fine-Grained Mixture-of-Experts Models.* `arXiv:2609.04575`. https://arxiv.org/abs/2609.04575 — Introduces Decoupled Renormalization ($k_1$ active, $k_2 > k_1$ normalization reference); directly evaluates `Qwen3.6-35B-A3B` ($8 \to 4$: −4.65 MMLU standard vs. −0.35 MMLU at $k_2 = 16$) and `Qwen3.5-397B-A17B` ($10 \to 5$: −0.55 pts); shows omitting renorm is catastrophic and PPL diverges from downstream task optima.
2. **Ebing, B. & Glavaš, G. (2026).** *Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs.* EMNLP 2026, `arXiv:2612.13386`. https://arxiv.org/abs/2612.13386 — Identifies renormalization-induced residual norm overshoot under $r \neq k_{\text{train}}$ and proposes parameter-free `token_alpha` (Eq. 4).
3. **SGLang PR #57122.** *[Feature][MoE] Support test-time TopK norm calibration ('Watch Your Norms', Eq. 4 token_alpha) for dynamic num_experts_per_tok.* `sgl-project/sglang` — Production CUDA-graph-compatible implementation of `--moe-topk-norm-calibration token_alpha` inside `sglang.srt.layers.moe.topk.TopK`.
4. **Lu, X. et al. (2024).** *Not All Experts are Equal: Efficient Expert Pruning and Skipping for Mixture-of-Experts Large Language Models.* ACL 2024, `arXiv:2402.14800`. https://arxiv.org/abs/2402.14800 — Introduces dynamic ratio-to-top-1 expert skipping ($w_{e_1} < \beta \cdot w_{e_0}$) and layer-wise redundancy analysis.
5. **Huang, Q. et al. (2024).** *Harder Tasks Need More Experts: Dynamic Routing in MoE Models.* ACL 2024, `arXiv:2403.07652`. https://arxiv.org/abs/2403.07652 — Introduces cumulative-probability (`top_p`) confidence-based dynamic expert routing showing harder reasoning tasks activate more experts while simple tokens drop below baseline $k$.
6. **Su, Z. et al. (2025).** *Unveiling Super Experts in Mixture-of-Experts Large Language Models.* `arXiv:2507.23279`. https://arxiv.org/abs/2507.23279 — Shows pruning just 3 Super Experts in `Qwen3-30B-A3B` collapses `down_proj` massive activations and attention sinks, breaking math and causing repetition loops.
7. **Wang, Z. et al. (2026).** *Where Prefill Expert Reduction Hurts MoE Models: A Few Prompt Tokens Carry Most of the Short-Answer F1 Loss.* `arXiv:2610.22454`. https://arxiv.org/abs/2610.22454 — Demonstrates prefill expert reduction loss concentrates on ~4% boundary tokens (first 8–32 instruction tokens in DeepSeek-V2-Lite; last 2 chat-template tokens in `Qwen3-30B-A3B`).
8. **Elastic MoE (2025).** *Elastic MoE: Unlocking the Inference-Time Scalability of Mixture-of-Experts.* `arXiv:2509.21892`. https://arxiv.org/abs/2509.21892 — Documents rapid degradation when naively increasing $k' > k_{\text{train}}$ on standard fixed-$k$ MoEs due to lack of learned co-activation, requiring specialized training (EMoE) for monotonic $k' > k_{\text{train}}$ scaling.
9. **Certain Head, Uncertain Tail (2026).** *Certain Head, Uncertain Tail: Expert-Sample for Test-Time Scaling in Fine-Grained MoE.* ICML 2026, `arXiv:2602.02443`. https://arxiv.org/abs/2602.02443 — Separates deterministic "certain head" experts (greedy accuracy) from "uncertain tail" experts (multi-sample `pass@n` diversity).
10. **Han, Y. et al. (2025).** *Dynamic Experts Search: Enhancing Reasoning in Mixture-of-Experts LLMs at Test Time.* `arXiv:2509.22572`. https://arxiv.org/abs/2509.22572 — Shows varying $k$ across reasoning rollouts yields complementary trajectories (low Jaccard overlap) for test-time search rather than higher single-pass accuracy.
11. **ACE (2026).** *ACE: Adaptive Calibration-Free Expert Skipping for MoE-based LLMs.* `arXiv:2609.05228`. https://arxiv.org/abs/2609.05228 — Offline spectral + router-conditioned calibration-free skipping achieving +4.15 pts over baseline 50% skipping on `Qwen3.6-35B-A3B`.
12. **Qwen Team (2025).** *Qwen3 Technical Report.* `arXiv:2505.09388`. https://arxiv.org/abs/2505.09388 — Documents Qwen3 fine-grained MoE routing with `norm_topk_prob=True` and global-batch load balancing.
13. **Open-source runtime references:** `ggml-org/llama.cpp` (`--override-kv <arch>.expert_used_count=int:K`, issues `#19528`, `#28380`); `vllm-project/vllm` (`fused_topk_router.py`, issues `#3838`, `#17150`).
14. **Repository primary sources:** `src/core/qwen35moe_runner.cpp`, `src/core/gemma4moe_runner.cpp`, `src/core/qwen4exp_metal_runner.cpp`, `src/core/expert_streamed.cpp`, `shaders/40_topk.metal`, `shaders/50_moe_gemm.metal`, `src/metal/moe_kernels.mm`, and internal attribution notes `docs/research/2026-12-23-joined-cb-decomposition.md`, `docs/research/2026-12-23-expert-cache-io.md`, `docs/research/2026-12-23-qwen36-bucket.md`, `docs/research/2026-12-23-gemma26b-bucket.md`, `docs/research/2026-12-23-qwen3next-bucket.md`, `docs/research/2026-12-23-qwen4-bucket.md`.
