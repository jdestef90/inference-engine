# KV-Cache Reuse, Prompt Caching, and Quantization for Low-TTFT Local Serving on Apple M1 (16 GB)

**Ticket:** [#5 — Research KV-cache reuse, prompt caching, and quantization for low-TTFT local serving](https://github.com/jdestef90/inference-engine/issues/5)  
**Target hardware:** Apple Silicon M1, 16 GB Unified Memory, internal NVMe SSD  
**Target workloads:** Single-user multi-turn chat and agentic coding (long system prompts, tool schemas, codebase context, frequent model swaps)

---

## Executive Summary

1. **Prefix-matching granularity:** Use a **token-level prefix trie / radix tree in RAM** (matching [`mlx-lm` `PromptTrie`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py) and [SGLang `RadixAttention`](https://arxiv.org/abs/2312.07104) with `page_size=1`), paired with **in-place trimmable KV buffers** (`offset -= n`) and **role-aware LRU eviction** (`assistant` → `user` → `system`). For **SSD persistence**, store KV states in **chunked/block-aligned extents** (e.g., 256-token or 1–4 MiB extents) rather than per-token files so NVMe reads remain sequential.
2. **KV-cache quantization:** Default to **8-bit (`Q8_0` / 8-bit group-64 affine)** for both Keys and Values. `Q8_0` cuts KV memory by **46.9%** (`1.0625 B/elem` vs `2.0 B/elem` for `F16`) with virtually lossless perplexity and coding/tool-calling fidelity. Reserve **4-bit (`Q4_0`, 71.9% reduction)** for extreme context pressure—and prefer **asymmetric `K=Q8_0, V=Q4_0`** over `K=Q4_0, V=Q4_0` because Key tensors exhibit persistent channel-wise outliers that degrade attention precision and code/diff accuracy under naive 4-bit quantization ([KIVI](https://arxiv.org/abs/2402.02750), [KVQuant](https://arxiv.org/abs/2401.18079)).
3. **RAM + SSD tiering on 16 GB Unified Memory:** Because M1 GPU and CPU share physical DRAM (with macOS defaulting `iogpu.wired_limit_mb` to ~75% / ~10.7–12 GB safe ceiling), **do not maintain separate L1-GPU and L2-CPU-RAM KV copies**. Use a **two-tier Unified-RAM + NVMe-SSD** hierarchy: an active/warm `LRUPromptCache` in Unified Memory (capped at ~1–2 GiB alongside a 4.5–9 GB Q4 model) backed by an **NVMe SSD tier** (`mmap` / `pread` contiguous extents).
4. **M1 SSD restore vs. re-prefill break-even:** Unlike datacenter GPUs (where H100 prefill exceeds 10,000 tok/s and SSD restore struggles to break even), an M1 8-core GPU prefills 7B/8B Q4 models at **~100–120 tok/s** and 14B Q4 models at **~55–65 tok/s**, while M1 internal NVMe reads sequentially at **~2.2–2.9 GB/s** (256 GB dual-NAND) to **~2.8–3.0 GB/s** (512 GB+). Even at a conservative **1.5 GB/s** effective restore rate into Unified Memory, restoring `Q8_0` KV cache runs at **~23,000–53,000 tok/s**—**200x–440x faster than re-prefill**. Across a model swap (where weights must be reloaded regardless), the incremental break-even prompt length for KV restore is **~10–50 tokens** (just enough to amortize ~10–100 ms of file open/metadata/buffer setup).

---

## 1. Prefix-Matching Granularity & Cache Structures

### Primary Implementations Compared

| System | Index Structure | Matching Granularity | Eviction / Reuse Mechanism | Persistence / Multi-Tier |
| :--- | :--- | :--- | :--- | :--- |
| **SGLang (`RadixAttention`)** ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104), [`radix_cache.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py)) | Compressed radix tree (`RadixKey`) | Token-level default (`page_size = 1`); configurable `(matched // page_size) * page_size` | Reference-counted LRU leaf eviction; splits edges on partial prefix match | **HiCache** ([LMSYS blog](https://lmsys.org/blog/2025-09-10-hicache/)): L1 GPU → L2 Host RAM → L3 SSD/remote (`write_through` / `write_through-selective`) |
| **`mlx-lm`** ([`mlx_lm/models/cache.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py)) | Token-level `PromptTrie` + `LRUPromptCache` | **Token-level**; can also match a *longer* cached sequence and `trim(num_to_trim)` (`offset -= n`) | 3-tier priority LRU (`["assistant", "user", "system"]`) bounded by `max_size` and `max_bytes` | `save_prompt_cache` / `load_prompt_cache` via `.safetensors` (`mx.save_safetensors` / `mx.load`) |
| **`llama.cpp` (`llama-server`)** ([`tools/server/README.md`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), [`include/llama.h`](https://github.com/ggml-org/llama.cpp/blob/main/include/llama.h)) | Per-slot token history + host RAM prompt cache (`--cache-ram`, [PR #16391](https://github.com/ggml-org/llama.cpp/pull/16391)) | Token-level longest common prefix; optional `--cache-reuse N` for mid-prompt KV shifting via RoPE | Slot similarity matching (`-sps`), `--ctx-checkpoints` ([PR #15293](https://github.com/ggml-org/llama.cpp/pull/15293)) for SWA/SSM/hybrid models | `llama_state_seq_save_file` / `llama_state_seq_load_file` and `/slots/{id}?action=save\|restore` |

### Key Takeaways for Single-User Agentic Coding

1. **Token-level matching in RAM eliminates block-alignment waste.** Agentic coding tools (system prompt + tool definitions + repository file tree + conversation turns) frequently diverge mid-block when a single tool output or file snippet changes. In `mlx-lm`'s `PromptTrie.search()`, if a cached branch is *longer* than the new prompt (e.g., an earlier turn or edited message), `LRUPromptCache.fetch_nearest_cache()` trims the tail in $O(1)$ (`self.offset -= n`) instead of discarding the entire trailing block.
2. **Priority-tiered LRU protects high-value prefixes.** `mlx-lm`'s `CacheOrder` (`["assistant", "user", "system"]`) ensures ephemeral assistant turns are evicted before user turns and shared system/tool prompts. For a single-user coding agent, pinning or prioritizing the `(system_prompt + tool_schemas + repo_context)` prefix prevents thrashing when long tool outputs arrive.
3. **Checkpoints for non-standard attention (SWA / hybrid).** As `llama.cpp` [PR #15293](https://github.com/ggml-org/llama.cpp/pull/15293) demonstrates, pure suffix trimming (`offset -= n`) only works for standard full-attention `KVCache` / `QuantizedKVCache`. Models with Sliding Window Attention (SWA) or recurrent/SSM layers (Mamba, Qwen3-Next/hybrid) cannot roll back overwritten state without periodic **context checkpoints** (`--ctx-checkpoints`, `--checkpoint-min-step`).
4. **Coarse extents on SSD, fine tokens in RAM.** While RAM indexing should be token-granular, persisting thousands of tiny per-token or 16-token files to SSD causes metadata and random-I/O collapse (as documented in [LMCache / Tutti](https://arxiv.org/abs/2502.15002)). On SSD, store **contiguous prefix snapshots or appendable 256-token / multi-MiB chunks** (e.g., matching `QuantizedKVCache.step = 256`), and trim any excess tokens in RAM after load.

---

## 2. KV-Cache Quantization & Quality Trade-Offs

### Memory Footprint by Quantization Format

From [`ggml/src/ggml-common.h`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) and [`mlx_lm/models/cache.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py):

- **`F16` / `BF16` (baseline):** `2.0000` bytes/element.
- **`Q8_0` (`ggml`: `QK8_0=32`, `2 + 32 = 34 B`):** `1.0625` bytes/element (**46.9% smaller** than `F16`). `mlx-lm` `QuantizedKVCache(group_size=64, bits=8)` uses `1 + 4/64 = 1.0625` bytes/element (uint32-packed + fp16 scale & bias).
- **`Q4_0` (`ggml`: `QK4_0=32`, `2 + 16 = 18 B`):** `0.5625` bytes/element (**71.9% smaller** than `F16`). `mlx-lm` `QuantizedKVCache(group_size=64, bits=4)` uses `0.5 + 4/64 = 0.5625` bytes/element.

Exact KV-cache size per token (`2 * n_layers * n_kv_heads * head_dim * bytes_per_elem`) for representative 16 GB-class coding models (verified from HuggingFace `config.json` for [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/raw/main/config.json) and [Qwen2.5-Coder-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct/raw/main/config.json)):

| Model (GQA Config) | `F16` / token | `Q8_0` / token | `Q4_0` / token | 32K ctx (`F16` → `Q8_0` → `Q4_0`) |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-Coder-7B** (`28L, 4 KV heads, d=128`) | 56.0 KiB | 29.75 KiB | 15.75 KiB | 1.75 GiB → **0.93 GiB** → 0.49 GiB |
| **Llama-3.1-8B** (`32L, 8 KV heads, d=128`) | 128.0 KiB | 68.0 KiB | 36.0 KiB | 4.00 GiB → **2.13 GiB** → 1.13 GiB |
| **Qwen2.5-Coder-14B** (`48L, 8 KV heads, d=128`) | 192.0 KiB | 102.0 KiB | 54.0 KiB | 6.00 GiB → **3.19 GiB** → 1.69 GiB |

### Quality & Accuracy Trade-Offs for Coding and Chat

1. **Why Keys and Values behave differently:**
   - **KIVI** ([Liu et al., ICML 2024](https://arxiv.org/abs/2402.02750)) established that **Key** caches contain persistent **channel-wise outliers** across tokens, whereas **Value** caches contain **token-wise outliers** across channels.
   - **KVQuant** ([Hooper et al., NeurIPS 2024](https://arxiv.org/abs/2401.18079)) further showed that Rotary Positional Embeddings (RoPE) smear Key channel distributions across positions, so standard per-token 4-bit quantization (`Q4_0` / `QuantizedKVCache(bits=4)`) introduces higher relative error in `K` than in `V`.
2. **Practical impact in `llama.cpp` (`-ctk` / `-ctv`) and `mlx-lm`:**
   - **`Q8_0` (`-ctk q8_0 -ctv q8_0`):** Widely validated in `llama.cpp` `llama-perplexity` (WikiText-2 + KL-divergence) as **virtually lossless** for Llama-3, Qwen2.5, and Mistral models, preserving exact syntax, JSON tool-call schemas, and diff-patching accuracy.
   - **`Q4_0` (`-ctk q4_0 -ctv q4_0`):** Measurably increases perplexity and KL divergence at long contexts (32K+), risking subtle reasoning drift, missed needle-in-a-haystack facts, or malformed structured tool calls/diffs in coding agents.
   - **Asymmetric (`-ctk q8_0 -ctv q4_0`):** Captures ~60% of `F16` savings while keeping `K` at 8-bit. *Caveat:* in `llama.cpp`, quantizing `V` requires Flash Attention (`-fa on`), and asymmetric `K`/`V` pairs can hit unoptimized/fallback paths on some backends unless native kernels support that exact pair.
   - **Decode-speed trade-off:** Dequantizing `Q4_0` on the fly during decode adds minor compute overhead at very long contexts compared to `F16`/`Q8_0`, though on memory-bandwidth-bound M1 (`68.25 GB/s` LPDDR4X), reducing KV bytes read per token by 2x (`Q8_0`) often *improves* or breaks even on decode latency at >8K context.

---

## 3. RAM + SSD Tiering Within a 16 GB Unified-Memory Budget

### The 16 GB M1 Memory Budget

On a 16 GB Apple M1 Mac, macOS enforces a default Metal wired memory limit (`iogpu.wired_limit_mb`) of **~75% (~10.7–12.0 GB)**; exceeding ~12–13 GB risks macOS memory pressure and anonymous swap thrashing. A realistic active budget:

- **macOS + IDE / Terminal / Agent:** ~3.5–4.5 GB
- **Model weights (Q4_K_M / 4-bit MLX):**
  - 7B/8B model: **~4.5–5.0 GB** → leaves **~6.5–8.0 GB** total, or **~3–5 GB** safe Metal headroom for active + warm KV cache.
  - 14B model: **~8.5–9.0 GB** → leaves only **~1.5–3.0 GB** safe Metal headroom for active KV cache (making KV quantization and SSD offloading mandatory for >16K context or multi-session switching).

### Recommended Tiering Architecture

1. **Eliminate the L1-GPU / L2-CPU-RAM split:** Unlike discrete-GPU servers (SGLang HiCache L1 HBM → L2 DRAM → L3 SSD), M1 Unified Memory allows CPU and Metal GPU to share the same physical pages (`MTLStorageModeShared` / MLX unified arrays). Maintaining a separate "host RAM" KV tier duplicates memory. Instead, use **one Unified-RAM `LRUPromptCache`** (holding active session + 1–2 recent warm prefixes, capped at e.g. `1.5–2.0 GiB` for 8B or `0.5–1.0 GiB` for 14B) + **one NVMe SSD tier**.
2. **Selective write-through to SSD:** Adopt SGLang HiCache's `write_through-selective` policy: persist prefixes to SSD **only when** (a) prefix length exceeds a threshold (e.g., $\ge 512$ tokens), (b) a prefix is hit $\ge 2$ times or tagged as `"system"`/`"repo"`, or (c) an entry is evicted from the RAM LRU or displaced by a **model swap**.
3. **Zero-copy / minimal-copy SSD restore:** Write KV cache extents in the exact quantized layout (`Q8_0` blocks or `QuantizedKVCache` uint32/scale/bias tensors) into contiguous, page-aligned files (`4 KiB` / `16 KiB` Apple Silicon page aligned) so `mmap` or `pread` loads directly into Unified Memory without CPU re-quantization or transpose overhead.

---

## 4. M1 Internal SSD Throughput vs. Re-Prefill Break-Even Analysis

### Primary Hardware & Runtime Baselines

- **Apple M1 internal NVMe SSD** ([Eclectic Light](https://eclecticlight.co/2021/05/12/how-fast-is-the-internal-ssd-in-an-m1-mac/), [9to5Mac](https://9to5mac.com/2021/04/12/m1-mac-ssd-speeds/)):
  - **256 GB (dual 128 GB NAND):** ~2,200–2,900 MB/s sequential read; ~2,100–2,250 MB/s sequential write.
  - **512 GB+:** ~2,800–3,000 MB/s sequential read; ~2,300–2,500 MB/s sequential write.
- **Apple M1 Metal prefill throughput** ([`llama.cpp` Apple Silicon benchmarks #4167](https://github.com/ggml-org/llama.cpp/discussions/4167)):
  - **7B/8B Q4_0 / Q4_K_M (`pp512`):** **~100–118 tok/s** (8-core GPU, 68.25 GB/s memory bandwidth).
  - **14B Q4_0 / Q4_K_M (`pp512`):** **~55–65 tok/s** (scales roughly inversely with active parameter count, and degrades further at long contexts due to $O(N^2)$ attention).

### Break-Even Calculation (KV Restore vs. Re-Prefill)

Assuming a conservative **1.5 GB/s** effective end-to-end SSD-to-Unified-Memory restore rate (accounting for POSIX `pread`/`mmap` + `.safetensors` or custom header parsing + Metal buffer binding) and **110 tok/s** prefill for 8B (`60 tok/s` for 14B):

| Model & KV Format | KV Bytes / Token | Effective SSD Restore Rate (@ 1.5 GB/s) | M1 Prefill Rate | Speedup | 8,192-Token Restore vs. Prefill |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-Coder-7B (`Q8_0`)** | 29.75 KiB | **~52,860 tok/s** | ~110 tok/s | **480x** | **0.16 s** vs. **74.5 s** |
| **Llama-3.1-8B (`F16`)** | 128.0 KiB | **~12,288 tok/s** | ~110 tok/s | **112x** | **0.67 s** vs. **74.5 s** |
| **Llama-3.1-8B (`Q8_0`)** | 68.0 KiB | **~23,130 tok/s** | ~110 tok/s | **210x** | **0.35 s** vs. **74.5 s** |
| **Qwen2.5-Coder-14B (`Q8_0`)** | 102.0 KiB | **~15,420 tok/s** | ~60 tok/s | **257x** | **0.53 s** vs. **136.5 s** |

Let $t_{\text{open}}$ be the fixed per-restore overhead (opening the file, validating the token-prefix hash/header, and binding the Unified Memory buffer, typically **10–50 ms**). Solving $N / R_{\text{prefill}} = t_{\text{open}} + N / R_{\text{restore}}$:

- For $t_{\text{open}} = 20\text{ ms}$ on Llama-3.1-8B (`Q8_0`):
  $$N_{\text{break-even}} \approx \frac{0.020\text{ s}}{\frac{1}{110} - \frac{1}{23130}} \approx \mathbf{2.2\text{ tokens}}$$
- Even with a pessimistic **$t_{\text{open}} = 100\text{ ms}$** (cold filesystem metadata + buffer setup) or fragmented I/O at **150 MB/s** (`~2,260 tok/s` restore):
  $$N_{\text{break-even}} \approx \mathbf{11\text{–}15\text{ tokens}}$$

**Across a model swap:** When swapping Model A → Model B → Model A, Model A's weights (~4.5–9 GB, ~2–4 s from SSD) must be reloaded whether you re-prefill or restore KV. Thus, the incremental cost of restoring Model A's KV cache from SSD is only **0.15–0.55 s** for 8K tokens (and writing it on swap-out at ~2.1–2.5 GB/s takes **0.10–0.26 s**), compared to **75–137 seconds** to re-prefill. In practice, setting a minimum persistence threshold of **256–512 tokens** guarantees a >100x net win while keeping SSD wear and metadata overhead negligible.

---

## 5. Concrete Recommendations for Design (#7)

1. **In-memory index:** Implement a **token-level prefix trie** with trimmable KV offsets (`offset -= n`) and a **role-prioritized LRU** (`assistant` → `user` → `system`) bounded by `max_bytes` in Unified Memory.
2. **Default KV precision:** Use **`Q8_0` (or 8-bit group-64 affine)** for both `K` and `V` as the default; offer `F16` as an opt-in and `K=Q8_0 / V=Q4_0` as an emergency memory-pressure fallback.
3. **SSD persistence format:** Persist KV caches in **contiguous, 16 KiB-aligned, 256-token-chunked** binary files storing the already-quantized `K`/`V` blocks and scales directly (no JSON/re-quantization on load), keyed by `(model_id, quant_config, token_prefix_hash)`.
4. **Eviction & swap policy:** Persist prefixes $\ge 512$ tokens on model swap or RAM LRU eviction (`write_through-selective`), and restore them via `pread` / `mmap` into Unified Memory on cache miss.

---

## Primary Sources

- Zheng et al., *"SGLang: Efficient Execution of Structured Language Model Programs"* (RadixAttention), NeurIPS 2024 — https://arxiv.org/abs/2312.07104
- SGLang `RadixCache` implementation (`page_size`, `RadixKey.match_at`) — https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py
- SGLang HiCache (Hierarchical KV Cache L1/L2/L3 & `write_through-selective`) — https://lmsys.org/blog/2025-09-10-hicache/
- `ml-explore/mlx-lm` cache implementation (`QuantizedKVCache`, `PromptTrie`, `LRUPromptCache`, `save_prompt_cache`, `load_prompt_cache`) — https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py
- `ggml-org/llama.cpp` server cache options (`--cache-reuse`, `--ctx-checkpoints`, `--cache-ram`) — https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- `ggml-org/llama.cpp` state persistence API (`llama_state_seq_save_file`, `llama_state_seq_load_file`) — https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h
- `ggml-org/llama.cpp` quantization block layouts (`block_q8_0`, `block_q4_0`) — https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h
- `ggml-org/llama.cpp` Apple Silicon M-series Metal benchmarks (`pp512`, `tg128`) — https://github.com/ggml-org/llama.cpp/discussions/4167
- Liu et al., *"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache"*, ICML 2024 — https://arxiv.org/abs/2402.02750
- Hooper et al., *"KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization"*, NeurIPS 2024 — https://arxiv.org/abs/2401.18079
- Qwen2.5-Coder-7B-Instruct & 14B-Instruct model architectures (`config.json`) — https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/raw/main/config.json and https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct/raw/main/config.json
- Apple M1 internal SSD sequential throughput benchmarks — https://eclecticlight.co/2021/05/12/how-fast-is-the-internal-ssd-in-an-m1-mac/ and https://9to5mac.com/2021/04/12/m1-mac-ssd-speeds/
