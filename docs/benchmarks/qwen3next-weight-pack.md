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

## 4. Packed vs raw decode (short tier, 256 tokens)

Two samples per source, same prompt and settings, alternated to spread any
drift. Expert-cache hit/miss counts are identical on both sources
(110,025 hits / 15,856 misses, hit rate **0.87**) because routing is
deterministic.

| Source | Decode tok/s | Median | Prefill tok/s | Expert-cache hit rate |
|---|---|---:|---:|---:|
| raw `.gguf` | 5.58, 5.60 | **5.59** | 3.05, 3.03 | 0.87 |
| `.m1pack` | 6.08, 6.20 | **6.14** | 3.40, 3.44 | 0.87 |

Packed / raw: **1.10x decode** (6.14 / 5.59) and **~1.13x prefill**
(~3.42 / ~3.04). The gain is the expected one: each expert miss is a single
aligned `pread()` from the pack instead of 2-3 unaligned reads from the GGUF.

Quiet Run labelling: the 1-minute load average was 1.6-2.05 during these runs
(another session was active on the host), so samples at or above 2.0 are
**contended**; all six runs are kept above, none is dropped. The hit rate
matches the #203 baseline exactly, and the packed/raw ratio is consistent
across both sample pairs, so contention does not change the conclusion.

## 5. Rotation gate

Unchanged: the decode-time expert rotation gate stays **deferred**. This
ticket only establishes that the pack is lossless and that the packed path is
at least as fast as the raw path.

## 6. Disk

The data volume had ~49 GiB free before packing and ~9.3 GiB while the
42.85 GB pack existed. The pack was deleted after measurement and the volume
returned to **49 GiB free**. The source GGUF was never touched.
