# Qwen4Exp Q8_0 Sparse Attention Indexer (#232)

## Summary

Added inline `Q8_0` KV Page dequantization inside the Sparse Attention Indexer gather kernel so `qwen4exp` full-attention layers run sparse block-gathered attention on the default `Q8_0` KV served path without falling back to dense attention or requiring `F16` KV.

## Changes

- **`shaders/sparse_indexer.metal`**: Added `si_gather_attention_q8_0`, matching the exact `Q8_0` page layout used by `fa_paged_q8_0` (34 bytes per 32-element block: `half` scale `d` followed by 32 signed `int8` quants). Dequantizes K and V inline during the online-softmax loop with per-position causal masking.
- **`src/metal/include/m1infer/metal/sparse_indexer.hpp` & `src/metal/sparse_indexer.mm`**: Added `SparseIndexer::encode_gather_attention_q8_0` and loaded the `si_gather_attention_q8_0` compute pipeline.
- **`src/core/include/m1infer/core/qwen4exp_attention.hpp` & `src/core/qwen4exp_attention.cpp`**: Removed the `F16`-only guard and dispatched `encode_gather_attention_q8_0` when `attn_cfg_.kv_type == KvQuantType::Q8_0`.
- **`src/core/include/m1infer/core/qwen4exp_metal_runner.hpp` & `src/core/qwen4exp_metal_runner.cpp`**:
  - Enabled `sparse_indexer_supported()` for both `F16` and `Q8_0` KV.
  - Enabled `indexer_k_pages` in `Qwen4ExpPrefixPoolConfig`, `create_state`, and `indexer_ready` for `Q8_0`.
  - Updated `bind_prefix_state` to release any standalone `kv.indexer_k_pages` buffer when binding to the pool and keep `state.indexer[l].capacity_tokens` synced to the pool's capacity.
- **`src/server/real_engine.cpp`**: `GET /status` now reports `sparse_indexer.enabled = true` on served `Q8_0` `qwen4exp` models.

## Synthetic Verification Results

Built in Release mode (`cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`).

| Test | Status | Notes |
| --- | --- | --- |
| `test_qwen4exp_sparse_indexer` | PASS (0.49 s) | Covers `si_gather_attention_q8_0` vs `si_gather_attention` (F16) and CPU Q8_0 reference (`cosine >= 0.9999`), Q8_0 dense fallback below `top_k` (bit-identical), Q8_0 sparse vs dense Q8_0 when all blocks selected (`cosine >= 0.9999`), and partial block selection vs F16 gather (`cosine >= 0.999`). |
| `test_qwen4exp_server` | PASS (1.76 s) | Verifies `has_sparse_indexer == true`, `sparse_indexer_enabled == true`, and empty `sparse_indexer_reason` on served `Q8_0`. |
| `test_qwen4exp_attention` | PASS (0.37 s) | Existing dense attention tests pass. |
| `test_server` | PASS (2.93 s) | Existing HTTP `/status` serialization tests pass. |
| `test_qwen4exp_metal_runner` | 13/14 targeted cases pass | Updated Prefix State ledger test to expect `indexer_page_bytes() > 0` for Q8_0; both `Prefix State is accounted in the Memory Ledger` and `trunk drives the Sparse Attention Indexer in the forward` pass. One unrelated F16 Mode-B decode test (`streamed experts are cache-accounted and evicted under a tiny Expert Cache`) failed on `got_more` (`cosine = -0.166923`). |

## Real-Model Parity & Quiet Run Status

Deferred during parallel subagent execution (#229, #230, #231 were concurrently compiling/running tests on the host, and `vm.swapusage` showed `370.81M` used). Run the following once the host is idle to close out the remaining acceptance criteria:

1. `Qwen4-35B-A3B` parity (`cosine >= 0.999`, greedy top-1 match) across Cold Prefill and branched Warm Prefix Turns above `2,048` tokens on default `Q8_0` KV.
2. Idle-host Quiet Run at `4,096+` context measuring full-attention speedup, shorter-context decode parity, and `0.00 MiB` swap growth.
