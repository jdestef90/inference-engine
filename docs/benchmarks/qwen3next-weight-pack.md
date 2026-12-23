# Qwen3-Next-80B-A3B Weight Pack build, verify and packed-path parity (#205)

**Spec:** #198 · **Ticket:** #205 · **Date:** 2026-12-23
**Machine:** Apple M1 (8-core GPU), 16 GiB unified memory, AC power.
**Model:** `/Users/justin/models/gguf/Qwen3-Next-80B-A3B-Instruct-IQ4_XS/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf`
(42,848,221,664 B; single shard).
**Pack:** `/Users/justin/models/gguf/Qwen3-Next-80B-A3B-Instruct-IQ4_XS/qwen3next-iq4xs.m1pack`
(built for this ticket, then deleted - it is rebuildable).
**Engine:** `m1infer` (Metal, Expert-Streamed, Q8_0 KV, default 13.5 GiB budget).

## 1. Build and verify

```sh
./build/src/cli/m1infer pack \
  /Users/justin/models/gguf/Qwen3-Next-80B-A3B-Instruct-IQ4_XS/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf \
  -o /Users/justin/models/gguf/Qwen3-Next-80B-A3B-Instruct-IQ4_XS/qwen3next-iq4xs.m1pack \
  --verify
```

```
packed .../qwen3next-iq4xs.m1pack arch=qwen3next layers=48 experts=512
  dense_tensors=699 expert_extents=24576 ple_extents=0
  dense_bytes=1771618304 expert_bytes=41070624768 ple_bytes=0
  total_bytes=42850205696 xxhash64=0x76da4c6b35450ffb
verified bit-for-bit parity OK
```

`--verify` re-reads the pack and compares checksum, 16 KiB alignment and every
dense/expert tensor bit-for-bit against the source GGUF: **PASS**.

## 2. Region classification (shared experts dense, routed experts streamed)

The GGUF has 843 tensors. The 48 MoE layers each contribute exactly three
routed-expert tensors (`ffn_{gate,up,down}_exps`), i.e. 144 expert tensors, and
843 - 144 = **699 dense tensors** - the number the pack reports. The expert
region holds 48 x 512 = **24,576 extents**; nothing else is there.

Shared-expert tensors (`ffn_gate_inp_shexp`, `ffn_{gate,up,down}_shexp`) are
therefore in the dense region, as required. `tests/test_weight_pack.cpp` pins
this with a synthetic `qwen3next` GGUF: the four `shexp` tensors resolve via
`find_dense_tensor()`, the three `ffn_*_exps` tensors do not, and only routed
experts produce extents.

Regions: dense 1.65 GiB (1,771,618,304 B, including 16 KiB padding),
experts 38.25 GiB (41,070,624,768 B), PLE 0, total 39.9 GiB.

## 3. Packed-path parity

Same prompt for every run:
`Explain why Apple Silicon unified memory helps local LLM inference.`
Greedy (`--temperature 0`), Q8_0 KV.

**Cold Prefill** (`--max-tokens 1 --dump-logits`, raw vs packed logits):

| Metric | Value |
|---|---|
| logit count | 151,936 |
| cosine | **1.00000000** |
| max / mean abs diff | 0 / 0 |
| top-1 | 8162 (both) |
| bit-identical | **yes** |

**Branched Warm Prefix** (packed only, `--warm-prefix --max-tokens 32
--branch-suffix " And then briefly continue."`):

```
parity cosine=1.000000 token_match=32/32 cache_n=13 restored=0
```

Both gates pass on the packed path: Prefill is bit-identical, and the warm
branch reproduces all 32 continuation tokens.

## 4. Packed vs raw A/B (short and medium tiers)

Re-run 2026-12-23 with a rebuilt pack: three samples per source per tier,
alternated (raw, packed, packed, raw, raw, packed) to cancel drift. Same
prompt, greedy (`--temperature 0`), Q8_0 KV, `--tier short|medium`. One bench
at a time; no builds or tests ran during measurement. Generated token counts
are identical per tier on both sources (256 short, 905 medium).

### Samples

| Tier | Source | Decode tok/s | Prefill tok/s | Hit rate | Load avg (1m, before -> after) |
|---|---|---:|---:|---:|---|
| short | raw | 5.64 | 2.85 | 0.87 | 1.30 -> 1.84 |
| short | packed | 6.24 | 3.36 | 0.87 | 1.84 -> 2.20 |
| short | packed | 6.16 | 3.43 | 0.87 | 2.20 -> 1.82 |
| short | raw | 5.62 | 2.99 | 0.87 | 1.82 -> 2.00 |
| short | raw | 5.58 | 3.05 | 0.87 | 2.00 -> 2.56 |
| short | packed | 6.17 | 3.36 | 0.87 | 2.56 -> 1.84 |
| medium | raw | 5.39 | 3.03 | 0.90 | 1.84 -> 1.78 |
| medium | packed | 5.88 | 3.37 | 0.90 | 1.78 -> 1.68 |
| medium | packed | 5.87 | 3.45 | 0.90 | 1.68 -> 1.56 |
| medium | raw | 5.38 | 3.03 | 0.90 | 1.56 -> 1.87 |
| medium | raw | 5.38 | 3.06 | 0.90 | 1.87 -> 2.25 |
| medium | packed | 5.86 | 3.36 | 0.90 | 2.25 -> 1.62 |

### Medians

| Tier | Metric | raw | packed | packed/raw |
|---|---|---:|---:|---:|
| short | decode tok/s | 5.62 | 6.17 | **1.10x** |
| short | prefill tok/s | 2.99 | 3.36 | **1.12x** |
| medium | decode tok/s | 5.38 | 5.87 | **1.09x** |
| medium | prefill tok/s | 3.03 | 3.37 | **1.11x** |

Hit/miss counts are identical for every pair at a given tier (short:
110,025 / 15,856 = 0.87; medium: 392,212 / 45,189 = 0.90) because routing is
deterministic. The packed advantage appears in all six paired samples on both
tiers and both metrics, so the direction and rough size hold.

Quiet Run labelling: the 1-minute load average never dropped below 1.30
(WindowServer and opencode sessions), so every sample is **contended** by the
stated rule; all are kept, none is dropped. Swap did not grow: 103.69 MiB used
across all 12 runs. Absolute tok/s are contended numbers; the ratio is the
usable result.

## 5. Rotation gate

Unchanged: the decode-time expert rotation gate stays **deferred**. This
ticket only establishes that the pack is lossless and that the packed path is
at least as fast as the raw path.

## 6. Disk

The data volume had ~49 GiB free before packing and ~9.3 GiB while the
42.85 GB pack existed. The pack was deleted after measurement and the volume
returned to **49 GiB free**. The source GGUF was never touched.
