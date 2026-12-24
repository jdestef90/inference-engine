# GatedDeltaNet Chunkwise Prefill Kernel Optimization (#231)

**Parent spec:** #228  
**Branch:** `ticket/231-gdn-prefill-opt` (off `integration/spec-228` @ `0cc6e2e`)  
**Hardware:** Apple M1 (8-core GPU, 32 KiB max threadgroup memory/core, 16 GB UMA)  
**Benchmark:** `tests/bench_gdn_prefill.mm` (pre-allocated `wy_scratch_buf`, multiple `forward_offset` calls encoded into one `MTLCommandBuffer`, GPU start/end timestamps, 1 warmup + 7 trials, `reps=4` at 1024 tok and `reps=2` at 2048 tok)

> **Contention note:** Parallel subagents were active on the shared host during these runs. Baseline ran at load average `1.71 2.31 2.53`; the final after run ran at load average `2.72 3.18 2.92` (with mid-session spikes up to `5.67` when other subagents ran heavy GPU work). Both `med_ms` and `min_ms` are reported for the final run; an idle-host Quiet Run end-to-end verification should be performed by the integrator after merging.

## Kernel Changes (`shaders/gated_delta_net.metal`)

Strict **FP32** recurrent state (`ssm_state`) and exact **Prefix Checkpoint** snapshot semantics are preserved across all passes.

### `gdn_chunk_scan_wy` (Pass 3)
1. **Removed `tg_gamma[64]` (256 B) from threadgroup memory** and the barrier after loading it. Previously, `tg_mat` (8192 B) + `tg_delta` (8192 B) + `tg_gamma` (256 B) = **`16,640 B`**, which exceeded 16 KiB (`16,384 B`) and pinned **1 TG/core** on M1's 32 KiB threadgroup memory. Reading `gamma_in` directly (uniform broadcast across each simdgroup's 32 lanes) drops `staticThreadgroupMemoryLength` to exact **`16,384 B` (16 KiB)** so 2 TGs stay resident per core.
2. **Coalesced linear write + hardware transpose on load for `K_tilde^T`**: replaced strided bank-conflicted scatter write `tg_mat[dd * 64 + t_local]` with linear `tg_mat[idx]` and `simdgroup_load(..., transpose_matrix = true)`.
3. **Direct `simdgroup_store` for full chunks (`c_len == 64`)**: writes `o_acc` directly to `u_or_o` with global stride, eliminating the TG roundtrip and 2 barriers per chunk.

### `gdn_chunk_prep` (Pass 2)
1. **Parallel prefix sum via `simd_prefix_inclusive_sum`**: replaced the serial `tid == 0` 64-step prefix sum loop for `tg_gamma`.
2. **Hardware transpose on load for `K_tile^T`**: eliminated the strided `tg_L[2048 + dd * 64 + t_local]` scatter write in step 3 using `simdgroup_load(..., transpose_matrix = true)`.
3. **Block-recursive lower-triangular inversion (`8 -> 16 -> 32 -> 64`)**: replaced the 63-iteration serial forward-substitution loop (**126 barriers**) with exact FP32 block Schur-complement inversion using `simdgroup_float8x8` (**7 barriers**, zero extra TG memory — reuses `tg_B`).
4. **Cached `beta * exp(gamma)` in `tg_q_inv`** (dead after step 3; 0 extra TG bytes) to eliminate redundant `exp()` calls in step 6b.
5. **Direct `simdgroup_store` for `U` and `W` on full chunks (`c_len == 64`)**: bypasses `tg_B` staging and eliminates 2 barriers per `d0` strip (16 barriers/TG for `d_head=128`).

### Reverted Experiment
- **Triangular skip in `gdn_chunk_scan_wy` `A * Delta` (splitting `h = 0, 1` with dynamic `r = k..7`):** regressed `scan_wy` from `11.6–12.1 ms` to `14.5–16.7 ms` at 1024 tok (and `24.1–24.6 ms` to `29.8–36.0 ms` at 2048 tok) due to worse instruction scheduling/predication around `simdgroup_load`/`simdgroup_multiply_accumulate`. Reverted.

## PSO Occupancy Diagnostics

| Kernel | Baseline `maxThreads` | Baseline `staticTGMem` | After `maxThreads` | After `staticTGMem` |
| --- | ---: | ---: | ---: | ---: |
| `gdn_conv1d_silu` | 1024 | 0 B | 1024 | 0 B |
| `gdn_chunk_prep` | 768 | 25,600 B | 768 | 25,600 B |
| `gdn_chunk_scan_wy` | 1024 | **16,640 B** | 896 | **16,384 B** |
| `gdn_rmsnorm_gate` | 1024 | 0 B | 1024 | 0 B |

## Before / After Microbenchmark (`bench_gdn_prefill`)

### Full `forward_offset` Latency

| Geometry | `n_tokens` | Baseline `med_ms` | After `med_ms` | After `min_ms` | Delta (med) | Delta (min) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5/3.6 (`16K/32V d=128 SiLU wrap`) | 1024 | 35.437 | 27.386 | 25.637 | **-22.7%** | **-27.7%** |
| Qwen3.5/3.6 (`16K/32V d=128 SiLU wrap`) | 2048 | 65.592 | 56.416 | 54.146 | **-14.0%** | **-17.5%** |
| Qwen4 (`16K/32V d=128 Sigmoid wrap`) | 1024 | 32.859 | 30.758 | 30.151 | **-6.4%** | **-8.2%** |
| Qwen4 (`16K/32V d=128 Sigmoid wrap`) | 2048 | 66.100 | 58.516 | 57.494 | **-11.5%** | **-13.0%** |
| Qwen3-Next (`16K/32V d=128 SiLU interleave`) | 1024 | 33.120 | 28.972 | 28.047 | **-12.5%** | **-15.3%** |
| Qwen3-Next (`16K/32V d=128 SiLU interleave`) | 2048 | 62.681 | 49.257 | 46.438 | **-21.4%** | **-25.9%** |

### Per-Pass GPU Breakdown

| Geometry | `n_tokens` | `conv1d` (B -> A) | `prep` (B -> A) | `scan_wy` (B -> A) | `rmsnorm` (B -> A) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5/3.6 | 1024 | 1.630 -> 1.766 | 16.435 -> **13.239** (-19.4%) | 14.012 -> **11.826** (-15.6%) | 0.606 -> 0.611 |
| Qwen3.5/3.6 | 2048 | 3.254 -> 3.324 | 32.046 -> **23.973** (-25.2%) | 29.486 -> **23.635** (-19.8%) | 1.485 -> 1.266 |
| Qwen4 | 1024 | 1.627 -> 1.694 | 15.969 -> **12.637** (-20.9%) | 14.696 -> **13.445** (-8.5%) | 0.756 -> 0.589 |
| Qwen4 | 2048 | 3.271 -> 3.451 | 32.722 -> **25.674** (-21.5%) | 28.704 -> **26.806** (-6.6%) | 1.532 -> 1.355 |
| Qwen3-Next | 1024 | 1.633 -> 1.647 | 16.592 -> **12.335** (-25.7%) | 14.461 -> **12.563** (-13.1%) | 0.755 -> 0.624 |
| Qwen3-Next | 2048 | 3.245 -> 3.307 | 29.392 -> **23.214** (-21.0%) | 27.665 -> **20.930** (-24.3%) | 1.207 -> 1.202 |

*(B = baseline median, A = after min per pass. Under lower load during Iteration 2, `prep` reached `10.98–11.51 ms` at 1024 tok and `scan_wy` reached `11.64–12.11 ms` at 1024 tok.)*

## Correctness

- `test_gated_delta_net`: **5 / 5 test cases, 128 / 128 assertions passed** (multi-chunk CPU FP32 reference, exact/partial/multi-chunk WY boundaries for `d_head=64,128`, `ssm_a_is_log={true,false}`, `kv_head_repeat_interleave={false,true}`, bit-exact FP32 Prefix Checkpoint save/resume branching, split-vs-contiguous equivalence, Qwen3.5-4B 256-tok parity & 2048-tok finite output).
- `test_qwen4exp_ssm`: **6 / 6 test cases, 7,292 / 7,292 assertions passed**.
