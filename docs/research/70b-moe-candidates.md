# 70B-class open-weight MoE candidates for `bmoe-server` 0.59.0 on a 16 GB M1 Mac mini

Status: survey / pre-benchmark. Date: 2026-12-22.
No model was downloaded or run for this document. Every size and parameter count below comes
from Hugging Face metadata or the GGUF repository file listing; every architecture-support
claim comes from the installed 0.59.0 binaries or the bmoe documentation.

## 1. Why a 40-140B MoE can beat a 95B-A7B model

With expert streaming, generation is dominated by the bytes read from disk per token, not by
total parameters:

```
bytes/token  ≈  (active experts × expert width × layers + always-on shared/dense) × bytes/weight
working set  ≈  (all experts × expert width × layers) × bytes/weight
cache cover  ≈  4096 MiB / working set
```

The reference point is NemoChonk-Nano-95B-A7B at IQ3_XXS (41.4 GB): ~4.8 tok/s generation,
~58 tok/s prefill at 128k context, 54-72 % expert-cache hits on this machine.
Two consequences drive the ranking:

1. A model with few, **small** experts per token wins even when it has more total parameters.
   Qwen3-Next-80B-A3B (512 experts, top-10, 512-wide experts) is an A3B model, so at the same
   bit width it reads fewer expert bytes per token than an A7B model, and its experts are small.
2. Cache hit rate rises with working-set coverage and routing skew. bmoe's own docs record a
   cache holding **13 % of the expert set serving 61.9 % of the reads** (measured planning doc,
   "Where the plan's numbers come from today": <https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/measured-planning.md>).

The 16 GB machine matters twice: the Metal wired limit leaves ~14.3 GB, and the dense
(non-expert) weights plus KV cache compete with the expert cache. Hybrid linear-attention
models (Qwen4, Qwen3.5/3.6, Qwen3-Next, Kimi-Linear) keep a small KV state, which is why they
are attractive at 128k context as well as at decode.

## 2. Method

- Candidate discovery: Hugging Face API model search over MoE families and the model lists of
  the publishing organisations, then `?expand[]=safetensors` for total parameters and
  `config.json` for expert counts, top-k and widths.
- Sizes: HF API `?expand[]=siblings&blobs=true` on the GGUF repositories named in the table
  (sums of shards; `mmproj`/MTP files excluded).
- Architecture support: the GGUF `general.architecture` string from HF's `expand[]=gguf`,
  checked against the names compiled into the installed libraries:

  ```sh
  strings ~/.local/opt/bmoe-0.59.0/libllama*.dylib | grep -x '<arch>'
  ```

  Found for: `qwen4exp`, `qwen4`, `qwen35moe`, `qwen3next`, `kimi-linear`, `bailingmoe3`,
  `glm4moe`, `mistral4`, `deepseek2`, `minimax-m2`, `nemotron_h_moe`, `hunyuan-moe`,
  `jamba`, `phimoe`, `llama`, `dbrx`, `qwen2moe`, `gpt-oss`.
  **Not** found: `bailingmoe2.5` (the GGUF architecture of Ling-2.6-flash).
- Speed: config-derived expert bytes per token and working-set size at IQ3_XXS (~3.06 bpw,
  ≈0.383 bytes/parameter), cross-checked against bmoe's measured `token_demand_MiB`
  (gpt-oss-120b top-4: **1815 MiB**, from
  <https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/cache-sizing.md>, "The cliff" section).
  These are estimates, not measurements on this machine.

### Uncertainty key

- **[M]** measured by someone, cited.
- **[C]** computed here from config values.
- **[E]** estimate that could move by 30-50 %.
- **[U]** unresolved: I could not pin it from public metadata.

## 3. Ranked shortlist

Ranking is by expected decode speed on this machine: primary = expert GiB read per token at
IQ3_XXS, secondary = 4096 MiB cache coverage of the working set, tertiary = active compute.
"Tier" is relative to the 95B-A7B reference (T1 = expected clearly faster, T2 = likely faster
or comparable, T3 = expected slower).

| # | Model (base) | Total / active | Experts (E, k, shared) | GGUF arch | License | IQ3_XXS | IQ4_XS | GiB/tok [C] | Cache cov. [C] | Tier |
|---:|---|---|---|---|---|---:|---:|---:|---:|:--:|
| 1 | Qwen4-35B-A3B | 56.8B / A3B | 256, 8, 1 | `qwen4exp` | Apache-2.0 | 28.74 | 32.04 | 0.40 | 35 % | T1 |
| 2 | Kimi-Linear-48B-A3B | 49.1B / A3B | 256, 8, 1 | `kimi-linear` | MIT | 19.65 | 26.46 | 0.59 | 24 % | T1 |
| 3 | Qwen3-Next-80B-A3B | 81.3B / A3B | 512, 10, 0 | `qwen3next` | Apache-2.0 | 30.80 | 42.60 | 0.54 | 15 % | T1 |
| 4 | Ling-3.0-flash | 127.5B / n/s | 512, 8, 1 | `bailingmoe3` | MIT | IQ3_M 55.66 | 68.04 | 0.76 | 9 % | T1 |
| 5 | Qwen3.5-122B-A10B | 125.1B / A10B | 256, 8, 1 | `qwen35moe` | Apache-2.0 | 44.75 | 60.23 | 1.45 | 10 % | T2 |
| 6 | Mistral-Small-4-119B | 119.4B / n/s | 128, 4, 1 | `mistral4` | Apache-2.0 | 42.80 | 58.13 | 1.61 | 10 % | T2 |
| 7 | gpt-oss-120b | 116.8B / A5.1B | 128, 4, 0 | `gpt-oss` | Apache-2.0 | MXFP4 63.39 | - | 1.77 | 7 % | T2 |
| 8 | Phi-3.5-MoE | 41.9B / A6.6B | 16, 2, 0 | `phimoe` | MIT | 18.37 (IQ3_M) | 22.32 | 1.79 | 28 % | T2 |
| 9 | Jamba-v0.1 | 51.6B / A12B | 16, 2, 0 | `jamba` | Apache-2.0 | Q3_K_S 22.29 | Q4_K_M 31.16 | 2.01 [E] | 25 % | T2 |
| 10 | GLM-4.5-Air | 110.5B / A12B | 128, 8, 1 | `glm4moe` | MIT | 51.45 | 60.48 | 2.50 | 11 % | T3 |
| 11 | Sarvam-105B | 106.0B / n/s | 128, 8, n/a | `deepseek2` | Apache-2.0 | Q4_K_M 64.20 | - | 2.22 [E] | 11 % | T3 |
| 12 | Solar-Open-100B | 102.7B / n/s | 128, 8, 1 | `glm4moe` | other | Q3_K_S 44.52 | 55.53 | 2.42 | 12 % | T3 |
| 13 | MiniMax-M2.5-REAP-139B-A10B | 139.2B / A10B | 154, 8, 0 | `minimax-m2` | other | Q3_K_S 60.15 | 75.04 | 2.50 | 8 % | T3 |
| 14 | Hunyuan-A13B | 80.4B / A13B | 64, 8 [U], 0 | `hunyuan-moe` | other | 34.23 | 42.92 | 3.44 | 15 % | T3 |
| 15 | Mixtral-8x7B | 46.7B / A12.9B | 8, 2, 0 | `llama` | Apache-2.0 | Q3_K_M 20.36 | Q4_K_M 26.44 | 4.02 | 25 % | T3 |
| 16 | Nemotron-3-Super-120B-A12B | 123.6B / A12B | 512, 22, 1 | `nemotron_h_moe` | other | 56.63 | 64.48 | [U] | [U] | T3 |
| 17 | Qwen2-57B-A14B | 57.4B / A14B | 64, 8, 0 | `qwen2moe` | Apache-2.0 | 23.60 (IQ3_XS) | 31.00 | [U] | [U] | T3 |
| 18 | GLM-4.6V (text backbone) | 107.7B / n/s | 128, 8, 1 | `glm4moe` | MIT | see GLM-4.5-Air | see GLM-4.5-Air | 2.50 | 11 % | T3 |

`n/s` = not stated in the model name; `-` = no standard IQ4/IQ3 file in the repositories
checked. The IQ3/IQ4 columns show IQ3_XXS/IQ4_XS where they exist and the nearest file
otherwise, named in the cell. Rows 16-18 are included for completeness; rows 1-15 are the
useful shortlist. Jamba's `2.01 [E]` assumes half of its 32 layers are MoE (hybrid
attention/Mamba stack); Hunyuan's assumes top-8.

Per-row sources: parameters, expert counts, top-k, widths and license come from the model page
listed in section 8 (or its `config.json`); quant sizes from the GGUF repository named there;
the architecture string from HF `expand[]=gguf`, checked against the 0.59.0 binary (section 2).
`GiB/tok` and `Cache cov.` are computed here from those config values.

Legacy outliers, not ranked: **Mixtral-8x22B** (140.6B, A39B, 8 experts top-2) and
**DBRX** (131.6B, A36B, 16 experts top-4) are both supported by bmoe but read tens of GiB per
token; they cannot beat the reference.

## 4. What the numbers say

### Tier 1: expected clearly faster than the reference

- **Qwen4-35B-A3B** is the fastest shape on paper: 256 experts of width 512, top-8 over 40
  mostly-linear-attention layers. Its working set is small enough that a 4096 MiB cache covers
  about a third of all experts, the best coverage in the survey.
  **Caveat [U]:** the 56.8B total is not 35B of experts. `config.json` has
  `ngram_vocab_size_base: 10000000` and a vision tower, so roughly 20B parameters are an
  n-gram embedding table. bmoe's streaming doc puts "an n-gram embedding table" on the dense
  side of the seam, i.e. **not streamed** ("What stays resident, by layout":
  <https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/which-models-stream.md>). On a
  16 GB machine that mapped table and the dense weights may eat the RAM the expert cache
  wants. Benchmark before trusting the #1 rank.
- **Kimi-Linear-48B-A3B** is the best combination of speed, cache coverage, file size and
  quant choice. 26 MoE layers, 256 experts of width 1024, top-8, one shared expert, and KDA
  linear attention on most layers.
- **Qwen3-Next-80B-A3B** is the best "more capable" option: 512 experts of width 512, top-10.
  bmoe's architecture survey counts 480 expert slices per token for a 512/10/48-layer model,
  about 25 % more reads than Qwen3-30B-A3B at the same bit rate
  (<https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/model-architecture-trends.md>,
  "Experts got smaller and more numerous"). Coverage is lower than Kimi's, so the hit rate is
  the risk.
- **Ling-3.0-flash** has one of the lowest expert-byte counts per token (0.76 GiB) despite 127.5B
  total, because its 512 experts are only 768 wide and it routes 8. Its working set is 43 GiB,
  so coverage is only 9 %; it relies on routing skew like the reference does.

### Tier 2: likely at or modestly above the reference

Qwen3.5-122B-A10B, Mistral-Small-4-119B, gpt-oss-120b, Phi-3.5-MoE and Jamba read 1.5-2.0 GiB
per token at IQ3, versus ~2.7 GiB for the reference [C]. Their extra cache coverage (Phi, Jamba)
or smaller active compute (gpt-oss A5.1B) helps; their larger working sets hurt. Expect roughly
1-2x the reference, not multiples.

### Tier 3: expected not faster

GLM-4.5-Air (2.50 GiB/token, 11 % coverage) is almost exactly the reference's I/O profile with
more active compute (A12B). Solar-Open-100B, Sarvam-105B and MiniMax-M2.5-REAP are in the same
band. Hunyuan-A13B, Mixtral-8x7B and Nemotron-3-Super (22 experts per token) are worse.

## 5. Disk feasibility (36 GB free)

Rule used: GGUF file + 15-20 GB working buffer <= 36 GB, so a file of at most ~16-21 GB.

| Model | Smallest useful quant | Size | Fits? |
|---|---|---:|---|
| Kimi-Linear-48B-A3B | IQ3_XXS / IQ3_XS | 19.65 / 20.44 GB | Yes (16.4 / 15.6 GB buffer) |
| Phi-3.5-MoE | IQ3_XS / IQ3_M | 17.10 / 18.37 GB | Yes (18.9 / 17.6 GB) |
| Jamba-v0.1 | Q2_K | 18.71 GB | Yes (17.3 GB) |
| Mixtral-8x7B | Q2_K | 15.64 GB | Yes (20.4 GB) |
| Qwen3-Next-80B-A3B | IQ1_S / IQ2_XXS | 16.18 / 21.01 GB | Yes, borderline (19.8 / 15.0 GB) |
| Qwen4-35B-A3B | IQ1_S | 21.27 GB | Borderline (14.7 GB buffer) |
| Qwen2-57B-A14B | Q2_K | 21.06 GB | Borderline (14.9 GB) |
| Hunyuan-A13B | IQ1_S | 24.58 GB | No |
| Qwen3.5-122B-A10B | IQ1_M | 34.22 GB | No |
| GLM-4.5-Air | IQ1_S | 38.50 GB | No |
| Mistral-Small-4-119B | IQ1_M | 32.31 GB | No |
| Solar-Open-100B | Q2_K | 37.69 GB | No |
| gpt-oss-120b | MXFP4 | 63.39 GB | No |
| Ling-3.0-flash | IQ2_K | 46.53 GB | No |
| Qwen3-Next (quality option) | IQ3_XXS | 30.80 GB | No |
| MiniMax-M2.5-REAP-139B | Q2_K | 50.82 GB | No |
| Nemotron-3-Super-120B | IQ1_M | 52.68 GB | No |
| Sarvam-105B | Q4_K_M | 64.20 GB | No |

So the only Tier-1 candidate you can actually install today at a sane quant is Kimi-Linear.
Qwen3-Next fits only at IQ1/IQ2. Qwen4-35B fits only at IQ1_S, below the 15 GB buffer rule.

## 6. Architecture support flags

- **Unsupported:** `Ling-2.6-flash` (107.5B) ships as `general.architecture = bailingmoe2.5`;
  the 0.59.0 libraries contain `bailingmoe`, `bailingmoe2` and `bailingmoe3`, but not
  `bailingmoe2.5`. Do not queue it for this build. (Ling-3.0-flash is `bailingmoe3` and is
  fine.)
- **Supported but hybrid/attention-specific:** `kimi-linear`, `qwen3next`, `qwen35moe`,
  `qwen4exp`, `nemotron_h_moe`. They are compiled in, but hybrid attention + MoE is exactly
  where "runs" and "runs fast" can diverge; benchmark.
- **Vision models:** GLM-4.6V's GGUF text backbone is `glm4moe`, so bmoe sees a supported MoE
  text graph; the vision projector is a separate `mmproj` file and is not needed for text.
- **Supported and boring:** `glm4moe`, `mistral4`, `deepseek2` (Sarvam), `minimax-m2`,
  `hunyuan-moe`, `jamba`, `phimoe`, `llama` (Mixtral), `qwen2moe`, `dbrx`, `gpt-oss`.

## 7. Top pick to benchmark

**Kimi-Linear-48B-A3B-Instruct, IQ3_XXS (19.65 GB) from
`bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF`.**

Why:

- Tier-1 I/O shape (0.59 GiB/token, ~24 % cache coverage) with A3B active compute and linear
  attention for 128k prefill.
- The only Tier-1 model whose IQ3 file fits 36 GB with a full 15-20 GB buffer.
- `kimi-linear` is compiled into 0.59.0, and the GGUF layout is the split
  `ffn_{gate,up,down}_exps` layout bmoe streams.
- MIT license, and the GGUF repo has a full IQ ladder (IQ1_S 10.5 GB to Q6_K 40.5 GB) for
  follow-up tests.

Suggested run (after downloading; **not** executed here; flags follow the installed
`README.txt` example, tune `-c` and the cache for this machine):

```sh
bmoe-server -m Kimi-Linear-48B-A3B-Instruct-IQ3_XXS.gguf \
  --moe-stream --overlap --dense-weights anon --cache-mb 4096 -c 32768
```

Second pick: **Qwen3-Next-80B-A3B-Instruct, IQ2_XXS (21.01 GB)** if capability matters more
than quant quality; it is the same A3B class with 80B of stored knowledge, but coverage drops
to 15 % and IQ2_XXS is a real quality compromise.

Honourable mention that cannot be installed: **Qwen4-35B-A3B** at IQ3_XXS (28.74 GB) is the
speed favourite if disk is freed; watch its dense n-gram table on a 16 GB machine.

## 8. Sources (primary)

Hugging Face model pages and API (parameter counts, configs, licenses):

- Qwen4-35B-A3B: <https://huggingface.co/Qwen/Qwen4-35B-A3B> (config: 40 layers, 256 experts, top-8, expert width 512; n-gram table)
- Qwen3.5-122B-A10B: <https://huggingface.co/Qwen/Qwen3.5-122B-A10B> (48 layers, 256 experts, top-8, width 1024, shared expert, 3-of-4 layers linear attention)
- Qwen3-Next-80B-A3B: <https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct> (48 layers, 512 experts, top-10, width 512)
- Kimi-Linear-48B-A3B: <https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct> (27 layers, 256 experts, top-8, width 1024, shared 1, KDA)
- Ling-3.0-flash: <https://huggingface.co/inclusionAI/Ling-3.0-flash> (42 layers, 512 experts, top-8, width 768)
- Ling-2.6-flash: <https://huggingface.co/inclusionAI/Ling-2.6-flash> (32 layers, 256 experts, top-8)
- GLM-4.5-Air: <https://huggingface.co/zai-org/GLM-4.5-Air> (46 layers, 128 experts, top-8, width 1408, shared 1)
- GLM-4.6V: <https://huggingface.co/zai-org/GLM-4.6V> (same MoE shape as Air)
- Mistral-Small-4-119B: <https://huggingface.co/mistralai/Mistral-Small-4-119B-2603> (36 layers, 128 experts, top-4, width 2048, shared 1)
- Solar-Open-100B: <https://huggingface.co/upstage/Solar-Open-100B> (48 layers, 128 experts, top-8, width 1280, shared 1)
- Sarvam-105B: <https://huggingface.co/sarvamai/sarvam-105b> (32 layers, 128 experts, top-8, width 2048)
- MiniMax-M2.5-REAP-139B-A10B: <https://huggingface.co/cerebras/MiniMax-M2.5-REAP-139B-A10B> (62 layers, 154 experts, top-8)
- Nemotron-3-Super-120B-A12B: <https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16> (88 layers, 512 experts, top-22, hybrid Mamba)
- gpt-oss-120b: <https://huggingface.co/openai/gpt-oss-120b> (36 layers, 128 experts, top-4)
- Hunyuan-A13B: <https://huggingface.co/tencent/Hunyuan-A13B-Instruct> (32 layers, 64 experts, width 3072)
- Phi-3.5-MoE: <https://huggingface.co/microsoft/Phi-3.5-MoE-instruct> (32 layers, 16 experts, top-2, width 6400)
- Jamba-v0.1: <https://huggingface.co/ai21labs/Jamba-v0.1> (32 layers, 16 experts, top-2, width 14336, hybrid)
- Mixtral-8x7B: <https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1> (32 layers, 8 experts, top-2)
- Mixtral-8x22B: <https://huggingface.co/mistralai/Mixtral-8x22B-Instruct-v0.1> (56 layers, 8 experts, top-2)
- Qwen2-57B-A14B: <https://huggingface.co/Qwen/Qwen2-57B-A14B-Instruct> (64 experts, top-8)

GGUF repositories (file sizes in section 3 and 5):

- `unsloth/Qwen4-35B-A3B-GGUF`, `unsloth/Qwen3.5-122B-A10B-GGUF`,
  `Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF`, `mradermacher/Qwen3-Next-80B-A3B-Instruct-i1-GGUF`,
  `unsloth/GLM-4.5-Air-GGUF`, `inclusionAI/Ling-3.0-flash-GGUF`,
  `mradermacher/Ling-3.0-flash-i1-GGUF`,
  `bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF`, `ggml-org/gpt-oss-120b-GGUF`,
  `unsloth/Mistral-Small-4-119B-2603-GGUF`, `bartowski/Phi-3.5-MoE-instruct-GGUF`,
  `DevQuasar/ai21labs.Jamba-v0.1-GGUF`, `TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF`.

bmoe documentation (all at <https://github.com/Helldez/BigMoeOnEdge>):

- `docs/which-models-stream.md` - layouts, shared experts, n-gram table on the dense side
- `docs/moe-streaming.md` - streaming mechanism, cache modes
- `docs/cache-sizing.md` - gpt-oss token demand 1815 MiB, cache cliff, decayed-frequency eviction
- `docs/measured-planning.md` - 13 % of the expert set serving 61.9 % of reads
- `docs/model-architecture-trends.md` - expert counts per model, 480 slices/token for 512/10
- `docs/benchmarks.md` - 16 GB Apple-silicon laptop: Qwen3.6-35B-A3B 22.4 tok/s; phone tables

Local verification: `bmoe-server --version` → 0.59.0;
`strings ~/.local/opt/bmoe-0.59.0/libllama*.dylib | grep -x '<arch>'` for architecture names.
