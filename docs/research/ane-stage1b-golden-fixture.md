# ANE Stage 1b: 4-bit single-layer parity and golden fixture (#244)

**Spec:** #233 · **Ticket:** #244 · **Date:** 2026-12-24
**Machine:** Apple M1 Mac mini (8-core GPU, 16-core ANE), 16 GB unified memory, macOS 26.6.2
**Toolchain:** Python 3.12 (`/tmp/ane-spike/bin/python`), `coremltools 9.0`, `numpy`, `scikit-learn`
**Model:** `Qwen3.5-4B-UD-Q4_K_XL.gguf` (`blk.0.*`)
**Fixture:** `tests/fixtures/ane_stage1a_qwen35_l0/` (`M=64`, seed 42, fp16 Stage 1a reference)
**Exporter:** `scripts/export_ane_stage1b.py`
**Golden package:** `/tmp/ane-stage1b/qwen35_4b_l0_m64_4bit.mlpackage`

## Verdict: NO-GO (strict 4-bit gate)

On Apple M1 with `coremltools 9.0` / macOS 26.6.2, **no tested 4-bit CoreML compression scheme satisfies both `MLNeuralEngineComputeDevice` placement AND `cosine >= 0.999` + exact greedy top-1 on `Qwen3.5-4B` layer 0.**

Per #244's go/no-go rule, we stop cleanly here without weakening thresholds or proceeding to Stage 2a.

### Summary of tested schemes (vs fp16 `weight.bin` = 225,777,344 B / 225.78 MB)

| Scheme | `weight.bin` (merged) | Compression | `MLComputePlan` | `pre.qkv` cos (top-1) | `pre.gate` cos (top-1) | `pre.alpha` cos (top-1) | `pre.beta` cos (top-1) | `post.x_out` cos (top-1) | Gate |
| --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- |
| fp16 baseline (Stage 1a) | 225.78 MB | 1.00× | ANE (4+14) | 1.000000 (64/64) | 1.000000 (64/64) | 1.000000 (64/64) | 1.000000 (64/64) | 1.000000 (64/64) | ref |
| `palettize4_kmeans` (`grp=32`, `constexpr_lut_to_dense`) | **56.49 MB** | **4.00×** | **ANE (4+14)** | 0.991556 (41/64) | 0.992258 (52/64) | 0.993461 (52/64) | 0.989224 (52/64) | 0.996615 (54/64) | **NO-GO** (acc) |
| `palettize4_uniform` (`grp=32`, `constexpr_lut_to_dense`) | 56.49 MB | 4.00× | ANE (4+14) | 0.925057 (36/64) | 0.924002 (30/64) | 0.968352 (44/64) | 0.913969 (32/64) | 0.976540 (32/64) | **NO-GO** (acc) |
| `palettize4_kmeans` + `enable_per_channel_scale` | 47.48 MB (pre) | ~1.33× | **CPU (4)** | 0.992945 (47/64) | 0.992909 (52/64) | 0.996750 (57/64) | 0.996640 (57/64) | — | **NO-GO** (CPU+acc) |
| `linear_u4_per_channel` (`constexpr_affine_dequantize`) | 56.54 MB | 3.99× | **ANE (4+14)** | 0.987729 (33/64) | 0.987429 (40/64) | 0.990146 (49/64) | 0.973868 (43/64) | 0.992889 (52/64) | **NO-GO** (acc) |
| `linear_u4_per_block32` (`constexpr_blockwise_shift_scale`) | 65.27 MB | 3.46× | **CPU (4+14)** | 0.996889 (51/64) | 0.996767 (53/64) | 0.996917 (53/64) | 0.997021 (54/64) | 0.998127 (60/64) | **NO-GO** (CPU+acc) |
| `linear_i4_per_block32` (`constexpr_blockwise_shift_scale`) | 63.50 MB | 3.56× | **CPU (4+14)** | 0.995340 (50/64) | 0.995171 (50/64) | 0.995454 (56/64) | 0.995235 (56/64) | 0.997240 (58/64) | **NO-GO** (CPU+acc) |
| *diag:* `palettize6_kmeans` (`grp=32`, pre-only) | 23.77 MB (pre) | ~2.66× | **ANE (4)** | 0.999517 (60/64) | 0.999544 (58/64) | 0.999581 (61/64) | 0.999374 (60/64) | — | **ANE + cos≥0.999** |
| *diag:* `linear_u8_per_channel` (`constexpr_affine_dequantize`) | **113.00 MB** | **2.00×** | **ANE (4+14)** | **0.999953** (63/64) | **0.999953** (64/64) | **0.999965** (63/64) | **0.999900** (62/64) | **0.999971** (64/64) | **ANE + cos≥0.999** |

Note: Switching from `mb.matmul` to `mb.linear` does **not** change M1 placement: `linear uint4 per_block=32`, `linear int4 per_block=32`, and even `int8 per_block=32` all fall back to `MLCPUComputeDevice`.

## Root causes

1. **M1 ANE does not support blockwise linear dequantization (`constexpr_blockwise_shift_scale`)**: Every `per_block=32` linear config (`uint4`, `int4`, `int8`, via both `mb.matmul` and `mb.linear`) is placed on `MLCPUComputeDevice`.
2. **Mixed-precision GGUF weights cause double-quantization error at 4-bit**: Layer 0 in `Qwen3.5-4B-UD-Q4_K_XL.gguf` is actually mixed-quant:
   - `blk.0.ffn_gate.weight`, `blk.0.ffn_up.weight`: `Q4_K`
   - `blk.0.attn_qkv.weight`, `blk.0.attn_gate.weight`: `Q5_K`
   - `blk.0.ffn_down.weight`: `Q6_K`
   - `blk.0.ssm_out.weight`: `Q8_0`
   - `blk.0.ssm_alpha.weight`, `blk.0.ssm_beta.weight`: `F16`
   Re-quantizing already-dequantized `Q5_K`/`Q6_K`/`Q8_0` weights to 4-bit drops even CPU `per_block=32` below `0.999` (`0.9968–0.9970` on `pre_gdn`).
3. **Top-1 on synthetic Gaussian projection outputs is sensitive to near-ties**: Even `linear_u8_per_channel` (`cos >= 0.99990`, `min_row >= 0.99950`, `max_abs <= 0.127`) disagrees on 1–2 of 64 rows in `pre_gdn` (`qkv` 63/64, `alpha` 63/64, `beta` 62/64) while hitting `64/64` on `gate` and `post.x_out`.

## Static weight footprint (extrapolated to 32 layers)

| Format | Per-layer `weight.bin` | 32-layer estimate |
| --- | ---: | ---: |
| fp16 baseline | 225.78 MB | ~7.22 GB |
| 4-bit `palettize4_kmeans` (ANE, fails acc) | 56.49 MB | ~1.81 GB |
| 4-bit `linear_u4_per_channel` (ANE, fails acc) | 56.54 MB | ~1.81 GB |
| 4-bit `linear_u4_per_block32` (CPU fallback) | 65.27 MB | ~2.09 GB |
| *diag:* 6-bit `palettize6_kmeans` (ANE, cos≥0.999) | ~85 MB | ~2.72 GB |
| *diag:* 8-bit `linear_u8_per_channel` (ANE, cos≥0.9999) | 113.00 MB | ~3.62 GB |

## Golden `.mlpackage` structure (for #235 reference)

Saved at `/tmp/ane-stage1b/qwen35_4b_l0_m64_4bit.mlpackage` (`palettize4_kmeans`, ANE-placed):

- `specificationVersion`: `9`
- `mlProgram.version`: `1`
- `opset` (both functions): `CoreML8`
- Functions:
  - `pre_gdn` (16 ops): 4 × (`constexpr_lut_to_dense`, `const` `transpose_x`, `const` `transpose_y`, `matmul`)
  - `post_gdn` (31 ops): 4 × (`constexpr_lut_to_dense`, `const`, `const`, `matmul`) + RMSNorm (`mul`, `reduce_mean`, `add`, `rsqrt`, `mul`, `const w_post_norm_to_fp16`, `mul`) + `silu` + `mul` + residual `add`s
- `constexpr_lut_to_dense` wire signature:
  - Inputs:
    - `indices`: `UINT4`, shape `[K, N]`, `blobFileValue` (`fileName="@model_path/weights/weight.bin"`, `offset=...`)
    - `lut`: `FLOAT16`, shape `[1, N / 32, 16, 1]`, `blobFileValue` (`fileName="@model_path/weights/weight.bin"`, `offset=...`)
  - Attributes: `name` (`immediateValue`)
  - Output: `FLOAT16`, shape `[K, N]`
- `weight.bin` binary layout (56,485,120 bytes):
  - Bytes `0..63`: 64-byte storage header (`uint32 count = 17`, `uint32 version = 2`, zero-padded)
  - Per blob (17 blobs = 8 `indices` + 8 `lut` + 1 `w_post_norm_to_fp16`):
    - 64-byte metadata header: `uint32 sentinel = 0xdeadbeef`, `uint32 mil_dtype` (`11` = `UINT4`), `uint64 size_in_bytes`, `uint64 offset` (byte offset of payload = metadata_offset + 64)
    - Raw payload bytes immediately following metadata (64-byte aligned)
- `Manifest.json`:
  - `"fileFormatVersion": "1.0.0"`
  - `"rootModelIdentifier"`: UUID pointing to `com.apple.CoreML/model.mlmodel`
  - `"itemInfoEntries"`: two entries (`model.mlmodel` and `weights` directory)

## Reproduce

```bash
/tmp/ane-spike/bin/python scripts/export_ane_stage1b.py \
  --scheme all \
  --pkg-out /tmp/ane-stage1b/qwen35_4b_l0_m64_4bit.mlpackage \
  --json-out /tmp/ane-stage1b/summary.json
```

## Decision options for Spec #233

- **Option A (recommended to evaluate):** Re-scope Stage 2a-i (#235) to emit **`linear_u8_per_channel` (`constexpr_affine_dequantize`)** instead of 4-bit — it already runs on M1 `MLNeuralEngineComputeDevice`, hits **`cos >= 0.99990`** (`post.x_out` `0.999971`, `64/64` top-1), requires **no k-means clustering** in C++ (fast offline `m1infer pack --ane`), and uses ~3.6 GB for 32 layers (needs Memory Ledger budget verification in #236/#246).
- **Option B:** Pivot to **6-bit `palettize_weights`** (~2.7 GB / 32 layers, `cos ~0.9995` on ANE), though k-means adds complexity to the zero-dependency C++ emitter.
- **Option C:** Stop Spec #233 on M1 if the 4-bit footprint (~1.8 GB) is a hard requirement.
