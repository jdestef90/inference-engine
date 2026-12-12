# Runtime Prefill & KV-Cache Bottlenecks on Apple Silicon (`llama.cpp`, `bmoe`, `llama-swap`, `MLX`)

> **Research Ticket:** [jdestef90/inference-engine#4](https://github.com/jdestef90/inference-engine/issues/4)  
> **Scope:** Primary-source analysis of prompt processing (prefill), MoE routing/streaming, and warm-prefix KV-cache reuse across `llama.cpp` (Metal + `llama-server`), `bmoe` (`Helldez/BigMoeOnEdge`), `llama-swap`, and `MLX` / `mlx-lm` on Apple Silicon (M1 baseline).

---

## Executive Summary

- **Cold dense long-prompt prefill on M1** is primarily **hardware-bound** by M1's GPU ALU throughput (~2.6 TFLOPS FP32 on base M1, no hardware INT8/FP4 matrix units) and unified memory bandwidth (~68.25 GB/s base M1). A custom engine cannot beat a well-tuned `mul_mm` / `steel` GEMM by ≥2× on long dense cold prefill.
- **Warm-prefix turns, quantized-KV prefill, small/medium-prompt MoE prefill, and model-swap turns** suffer from **large architectural overheads** in `llama-server`, `bmoe`, and `llama-swap` that a stripped-down, single-machine Apple Silicon engine *can* beat by **≥2× TTFT**:
  1. **Zero-copy UMA prefix-trie KV reuse** instead of `llama-server`'s `llama_state_seq_get/set_data_ext` host-buffer serialization or `bmoe`'s single-entry `LastPrefixCache`.
  2. **Eliminating `llama.cpp`'s quantized-KV prefill dequantization pass** (2 extra kernels + concurrency barrier in `ggml_metal_op_flash_attn_ext`).
  3. **Larger physical prefill batches (`≥2048` vs `llama-server` default `n_ubatch=512`) and reduced MoE dispatch barriers** (avoiding `MUL_MAT_ID`'s 3-kernel + barrier sequence per layer).
  4. **In-process model residency** instead of `llama-swap`'s OS process kill/spawn + `/health` polling.

---

## 1. Where `llama.cpp` (Metal) and `llama-server` Lose Time

### 1.1 Metal Backend (`ggml-metal`)

1. **Quantized Prefill GEMM (`kernel_mul_mm`) & Scale Pass**
   - `kernel_mul_mm` uses fixed `NR0 = 64`, `NR1 = 32`, `NK = 32` tiles with `simdgroup_float8x8` accumulators, dequantizing quantized weight blocks into threadgroup shared memory (`sa`/`sb`) on every `NK = 32` loop step ([`ggml/src/ggml-metal/kernels/mul_mm.metal`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/kernels/mul_mm.metal)).
   - For small prompt/decode batches (`ne11 <= 8` with `F32` activations), `ggml_metal_op_mul_mat_impl` falls back to `mul_mv_ext` (vector-matrix) rather than `mul_mm` ([`ggml/src/ggml-metal/ggml-metal-ops.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-ops.cpp)).
   - When a quantized `MUL_MAT` or `MUL_MAT_ID` carries an external weight scale (`ggml_get_src_scale(op, 0)`), `ggml_metal_op_mul_mat_scale` inserts a full concurrency barrier (`ggml_metal_op_concurrency_reset`) and dispatches a separate scaling kernel ([`ggml/src/ggml-metal/ggml-metal-ops.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-ops.cpp)).

2. **MoE `MUL_MAT_ID` 3-Kernel + Barrier Sequence**
   - Every MoE `GGML_OP_MUL_MAT_ID` on Metal (`ggml_metal_op_mul_mat_id_impl`) dispatches **three separate kernels with a synchronization barrier** ([`ggml/src/ggml-metal/ggml-metal-ops.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-ops.cpp)):
     1. `kernel_mul_mm_id_map0`: single-threadgroup dispatch (`1x1x1`, `ne02` threads) to build the `(expert, first_entry, valid_rows)` tile map (`bid_tpe`, `bid_ids`).
     2. `kernel_mul_mm_id_zero`: zeroes output rows not owned by any expert.
     3. `ggml_metal_op_concurrency_reset(ctx)`: full barrier waiting for the ID map.
     4. `kernel_mul_mm_id`: computes `64x32` tiles across `max_tiles = (n_rows + 31)/32 + min(ne02, n_rows) - 1`.
   - When `n_tokens` per expert is small (e.g., short prompts or 64–128 experts), `max_tiles` emits up to one partial `32`-row tile *per active expert*, causing severe tile under-utilization and repeated weight reads from unified memory.

3. **Quantized KV-Cache Dequantization Pass in Prefill FlashAttention**
   - In `ggml_metal_op_flash_attn_ext`, only the decode `vec` path (`fa_vec_*`) dequantizes quantized KV cache inline. On the non-`vec` prefill path, if `dequant_kv` is true, `llama.cpp` dispatches **`kernel_flash_attn_ext_kv_<type>_f16` for K and V into a temporary F16 buffer (`bid_kv_f16`), inserts a `ggml_metal_op_concurrency_reset` barrier, and then runs FlashAttention on F16** ([`ggml/src/ggml-metal/ggml-metal-ops.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-ops.cpp)). On warm-prefix turns with long cached context and quantized KV, this re-reads and materializes the entire cached K/V history to F16 on every prefill chunk.

### 1.2 `llama-server` (`tools/server`)

1. **Default Physical Batch Cap (`n_ubatch = 512`)**
   - `common_params` defaults to `n_batch = 2048` and `n_ubatch = 512` ([`common/common.h`](https://github.com/ggml-org/llama.cpp/blob/master/common/common.h)). Prompts >512 tokens are chunked into 512-token physical graphs, increasing per-graph dispatch/barrier overhead and reducing `M` per expert in MoE models.
2. **Host-RAM Serialization in `server_prompt_cache`**
   - When a slot is saved to or restored from `server_prompt_cache`, `server-context.cpp` and `server-slot-sched.cpp` copy the slot's KV/recurrent state into/out of a `std::vector<uint8_t>` via `llama_state_seq_get_data_ext` and `llama_state_seq_set_data_ext` ([`tools/server/server-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp), [`tools/server/server-slot-sched.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-slot-sched.cpp)). Even on Apple Silicon UMA, evicted/restored prefixes pay full KV-state serialization and copy overhead.
3. **Slot Reuse & Hybrid/SWA Constraints**
   - `n_cache_reuse` defaults to `0` (KV shifting disabled by default) and `slot_prompt_similarity` defaults to `0.1f` ([`common/common.h`](https://github.com/ggml-org/llama.cpp/blob/master/common/common.h)).
   - For recurrent or hybrid models (`llama_model_is_recurrent` / `llama_model_is_hybrid`), `n_swa_reuse` is forced to `0` ([`tools/server/server-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp)), preventing arbitrary mid-sequence KV trimming and forcing rollback to discrete checkpoints (`server_prompt::get_reuse`) or full re-prefill.

---

## 2. Where `bmoe` (`Helldez/BigMoeOnEdge`) Loses Time

`bmoe` is a single-session streaming MoE engine built on `llama.cpp` ([`Helldez/BigMoeOnEdge`](https://github.com/Helldez/BigMoeOnEdge/blob/main/README.md)), so it inherits `ggml-metal`'s kernel and `llama_state_seq_*` mechanics while adding streaming-specific bottlenecks:

1. **2-Layer `DeviceArena` Pacing for Prefill (`PrefillPath`)**
   - When an MoE model exceeds device memory, `bmoe` cannot keep dense layer weights resident on Metal (which would double-consume RAM against the expert cache). Instead, `PrefillPath` streams dense layer weights **two layers at a time** through a `DeviceArena`, paced at each layer's last node ([`core/src/engine/prefill_path.cpp`](https://github.com/Helldez/BigMoeOnEdge/blob/main/core/src/engine/prefill_path.cpp)).
2. **Router Interception & Flash-Streamed Cold Experts (`RouterHook` + `ExpertStreamSource`)**
   - `RouterHook` intercepts `GGML_OP_MUL_MAT_ID` via `llama.cpp`'s `cb_eval` hook ([`core/src/moe/router_hook.cpp`](https://github.com/Helldez/BigMoeOnEdge/blob/main/core/src/moe/router_hook.cpp)). Experts missing from the RAM/VRAM `CacheFill` pool are read synchronously/on-demand from NVMe/flash via `O_DIRECT` `FileReader` ([`core/src/moe/row_stream.cpp`](https://github.com/Helldez/BigMoeOnEdge/blob/main/core/src/moe/row_stream.cpp), [`README.md`](https://github.com/Helldez/BigMoeOnEdge/blob/main/README.md)). During prefill (when a batch of tokens activates a large union of experts across layers), cold-expert flash I/O dominates TTFT.
3. **Single-Entry Prefix Cache (`LastPrefixCache`)**
   - `bmoe`'s decider prefix cache (`LastPrefixCache`) stores only **one** `(tokens_, state_)` entry using `backend.save_state` / `load_state` ([`core/src/engine/decide/prefix_cache.cpp`](https://github.com/Helldez/BigMoeOnEdge/blob/main/core/src/engine/decide/prefix_cache.cpp)), so alternating conversations or multi-branch agent calls miss the cache entirely.
4. **Wide-Batch Memory Coupling**
   - `bmoe` defaults `n_ubatch` up to `ubatch_auto_max = 8192` (`n_batch = n_ctx`) for single-pass prefill ([`core/include/bmoe/config.h`](https://github.com/Helldez/BigMoeOnEdge/blob/main/core/include/bmoe/config.h), [`core/src/engine/runtime.cpp`](https://github.com/Helldez/BigMoeOnEdge/blob/main/core/src/engine/runtime.cpp)), which avoids `llama-server`'s 512-token chunking penalty when memory permits, but forces `bmoe` to trade compute-buffer reservation directly against expert-cache capacity.

---

## 3. `llama-swap` Overhead

[`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap/blob/main/llama-swap.go) is an out-of-process Go HTTP proxy and process supervisor ([`internal/process/process.go`](https://github.com/mostlygeek/llama-swap/blob/main/internal/process/process.go)):
- Switching models tears down the active `llama-server` OS process, spawns a new child process, and polls `/health` until `StateReady` before forwarding the request.
- Every swap incurs full process cold-start, `mmap` page-faulting, Metal pipeline/buffer setup, and **100% cold KV cache**—making cross-model TTFT multi-second regardless of prompt length.

---

## 4. How `MLX` / `mlx-lm` Compares on M1 Prefill & KV-Cache Reuse

1. **Quantized Prefill & MoE (`mlx/backend/metal/quantized.cpp`)**
   - On M1 (`arch_gen == 13`, no M5 NAX `arch_gen >= 17`), `dispatch_qmm_t` routes small `M` to `qmv` up to `get_qmv_batch_limit` (`6–14` rows on M1 base/Pro/Max, `12–32` on Ultra `'d'`) and switches to `qmm_splitk` / `qmm` above that ([`mlx/backend/metal/quantized.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/quantized.cpp)).
   - For MoE, `gather_qmm` on M1 (non-NAX path) dispatches a single fused Metal kernel with `bm = 32, bn = 32, bk = 32` tiles ([`mlx/backend/metal/quantized.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/quantized.cpp)), avoiding `llama.cpp`'s 3-kernel + barrier `map0` / `zero` / `mul_mm_id` dance, though small per-expert `M` still hits bandwidth limits.
2. **Attention Prefill (`scaled_dot_product_attention.cpp`)**
   - Prefill uses `steel_attention` (`bq = 64, bk = 32`) fused FlashAttention ([`mlx/backend/metal/scaled_dot_product_attention.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/scaled_dot_product_attention.cpp)), without `llama.cpp`'s separate full-KV-to-F16 materialization pass on standard `KVCache`.
3. **Larger Default Prefill Chunks (`prefill_step_size = 2048`)**
   - `mlx_lm.generate` and `mlx_lm.server` default to `prefill_step_size = 2048` ([`mlx_lm/generate.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py), [`mlx_lm/server.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server.py))—4× `llama-server`'s `n_ubatch = 512`.
4. **In-Place Prefix-Trie KV Reuse (`LRUPromptCache` + `KVCache`)**
   - `KVCache` pre-allocates buffers in `step = 256` token increments ([`mlx_lm/models/cache.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py)).
   - `LRUPromptCache` indexes live cache objects in a `PromptTrie` and trims divergent suffixes in-place via `trim_prompt_cache` ([`mlx_lm/models/cache.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py)), avoiding `llama_state_seq_*` host-buffer serialization/copying on warm-prefix turns.

---

## 5. Fundamental M1 Hardware Limits vs. Beatable Architectural Overhead (≥2× TTFT)

| Regime / Bottleneck | Root Cause | Fundamental M1 Limit or Architectural Overhead? | Can a Stripped-Down Engine Beat by ≥2× TTFT? |
| :--- | :--- | :--- | :--- |
| **Long dense cold prefill (e.g., 4k–16k tokens, F16/Q4)** | M1 8-core GPU ~2.6 TFLOPS FP32, no INT8/FP4 matrix units (pre-M5 NAX), ~68.25 GB/s base UMA bandwidth | **Fundamental M1 hardware** | **No** (already compute-bound near hardware ceiling in `mul_mm` / `steel`) |
| **Out-of-RAM MoE cold expert streaming** | NVMe/flash I/O latency & bandwidth for cold routed experts (`bmoe`) | **Fundamental I/O + memory limit** | **No** (unless model fits in RAM or experts are pre-cached) |
| **Warm-prefix multi-turn / branching agent turns** | `llama-server` `llama_state_seq_get/set_data_ext` serialization, `n_cache_reuse=0`; `bmoe` single-entry `LastPrefixCache` | **Architectural overhead** | **Yes** — zero-copy UMA prefix-trie `KVCache` (like `mlx-lm` `LRUPromptCache`) + in-place trim |
| **Quantized-KV prefill with long cached prefix** | `llama.cpp` `ggml_metal_op_flash_attn_ext` materializes full K/V to `bid_kv_f16` + barrier before FA | **Architectural overhead** | **Yes** — inline dequantization in prefill FA or FP16/BF16 KV on UMA |
| **Model-swap turns (`llama-swap`)** | Child-process kill/spawn + `/health` polling + Metal init + cold KV | **Architectural overhead** | **Yes** — single-process multi-model residency / shared Metal context |
| **Short/medium MoE prefill (`M` ~ 16–512)** | `llama-server` `n_ubatch=512` chunking + `MUL_MAT_ID` 3-kernel/barrier + `mul_mat_scale` barrier | **Architectural overhead** (up to M1 bandwidth floor) | **Yes** — `ubatch ≥ 2048` + fused `gather_qmm` / inline scale |

---

## Primary Sources

- `ggml-org/llama.cpp`: [`ggml-metal-ops.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-ops.cpp), [`mul_mm.metal`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/kernels/mul_mm.metal), [`server-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp), [`server-slot-sched.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-slot-sched.cpp), [`common/common.h`](https://github.com/ggml-org/llama.cpp/blob/master/common/common.h)
- `Helldez/BigMoeOnEdge` (`bmoe`): [`README.md`](https://github.com/Helldez/BigMoeOnEdge/blob/main/README.md), [`prefill_path.cpp`](https://github.com/Helldez/BigMoeOnEdge/blob/main/core/src/engine/prefill_path.cpp), [`router_hook.cpp`](https://github.com/Helldez/BigMoeOnEdge/blob/main/core/src/moe/router_hook.cpp), [`row_stream.cpp`](https://github.com/Helldez/BigMoeOnEdge/blob/main/core/src/moe/row_stream.cpp), [`prefix_cache.cpp`](https://github.com/Helldez/BigMoeOnEdge/blob/main/core/src/engine/decide/prefix_cache.cpp), [`config.h`](https://github.com/Helldez/BigMoeOnEdge/blob/main/core/include/bmoe/config.h), [`runtime.cpp`](https://github.com/Helldez/BigMoeOnEdge/blob/main/core/src/engine/runtime.cpp)
- `mostlygeek/llama-swap`: [`llama-swap.go`](https://github.com/mostlygeek/llama-swap/blob/main/llama-swap.go), [`internal/process/process.go`](https://github.com/mostlygeek/llama-swap/blob/main/internal/process/process.go)
- `ml-explore/mlx`: [`quantized.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/quantized.cpp), [`quantized.h`](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h), [`scaled_dot_product_attention.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/scaled_dot_product_attention.cpp)
- `ml-explore/mlx-lm`: [`cache.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py), [`generate.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py), [`server.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server.py)
- Apple Silicon M1 specs & Metal `simdgroup_matrix`: [Apple Metal Shading Language / Unified Memory](https://developer.apple.com/metal/)
