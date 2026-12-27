# NemoChonk Nano 95B A7B (UD-IQ3_XXS) on bmoe-server 0.59.0, 16 GB M1 Mac mini

**Scope.** Runtime settings for `NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf`
(41.40 GB decimal, 39 GiB on disk, one file) from
`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, served by `bmoe-server` 0.59.0 on a 16 GB
M1 Mac mini (Metal wired limit 14,336 MB, internal SSD measuring ~3.5 GB/s).

**Method.** Primary sources only: the Mistral and Unsloth model cards, Unsloth's run guide,
bmoe 0.59.0's own documentation and its shipped parameter table
(`bmoe-cli --describe-params`), and llama.cpp source. Local measurements come from the logs
under `~/models/gguf/nemochonk-bench/` and the facts supplied with this request. No config or
model file was modified.

**Evidence labels**

| Label | Meaning |
|---|---|
| `[D]` | Documented by the model publisher or by bmoe/llama.cpp's own docs |
| `[S]` | Read from engine/library source code |
| `[M]` | Measured on this machine (benchmark log or shipped parameter table) |
| `[A]` | Arithmetic on primary numbers, whose inputs are cited |
| `[I]` | Inference from primary facts, not itself measured |
| `[X]` | Speculation, or untested on this model and machine |

---

## 1. What the publishers specify

### 1.1 Model facts

| Fact | Value | Source |
|---|---|---|
| Total / active parameters | 95.2 B / 6.7 B | `[D]` [Mistral card § Specifications](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| Context window | 1,048,576 tokens | `[D]` Mistral card; GGUF `nemochonk.context_length = 1048576` `[M]` (`iq3_full128k_ub512.log`) |
| Routed / used / shared experts | 512 / 10 / 1 | `[D]` Mistral card ("512 routed experts (top-10) plus a shared expert"); GGUF `expert_count=512`, `expert_used_count=10`, `expert_shared_count=1` `[M]` |
| Architecture | 40 blocks, 8 with KV attention, the rest GDP linear-attention/SSM | `[D]` Mistral card ("GDP linear-attention hybrid"); `[M]` `block_count=40`, `head_count_kv` has eight non-zero entries, `ssm.state_size=128` |
| Tokenizer | n4-v6, 262,144 entries | `[D]` Mistral card |
| Native precision | MXFP4 | `[D]` Mistral card |
| License | Mistral 5 Ecosystem Open-Weight License | `[D]` Mistral card |

The base model card is Mistral's. NVIDIA is named as the co-pretraining partner ("jointly
pretrained with NVIDIA through the Nemotron Coalition") `[D]`; no separate NVIDIA-published
NemoChonk runtime card was located in the sources searched, so there is no NVIDIA KV-cache or
sampling guidance to apply.

### 1.2 This exact quant: UD-IQ3_XXS

Unsloth's guide publishes per-quant KLD/top-1 numbers against its lossless `UD-Q8_K_XL` `[D]`
([Unsloth guide § GGUF KLD Benchmarks](https://unsloth.ai/docs/models/mistral-5-nemochonk)):

| Metric (UD-IQ3_XXS) | Value |
|---|---|
| Disk size | 41.40 GB |
| Average top-1 agreement | **92.19 %** |
| Average KLD | **0.0418** |
| Code top-1 | 95.3 % |
| Math top-1 | 96.9 % |
| Multilingual top-1 | 90.5 % |
| 32K long-context top-1 | 91.9 % |
| 128K long-context top-1 | 95.9 % |

For comparison, `UD-Q4_K_XL` scores 98.28 % average top-1 / 0.0016 KLD `[D]` (same table).
The 3-bit quant is therefore already spending a visible part of the quality budget, most of
all on multilingual and 32K-context inputs. **This is the main IQ3-specific note: do not add
another lossy default on top without evaluating it.**

Unsloth's memory table puts 3-bit GGUFs (41.4-49.9 GB) on machines with **48-64 GB** of RAM `[D]`
(guide § Usage Guide). A 16 GB machine is far below that, which is why expert streaming is
mandatory here, not optional.

### 1.3 Sampling, context and KV guidance

- **Sampling:** `temperature=1.0`, `top_p=1.0`, `min_p=0.005` `[D]` ([Mistral card § Usage Guidelines](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)). Unsloth's llama.cpp example also passes `--top-k 0` `[D]`.
- **Context:** 1M is supported `[D]`, but neither publisher gives a KV-cache size, a KV type, or a recommended context for a 16 GB machine. That is a documentation gap, not an endorsement of 1M.
- **Reasoning effort:** `low` / `high` / `max`, default `high` `[D]`.
- **MTP:** Unsloth ships a 3.53 GB Q8_0 MTP sidecar for speculative decoding `[D]`; it is not in the local model directory, and speculative rollback is problematic on this hybrid anyway (§3.3).
- **Vision:** Unsloth ships `mmproj-*` projectors `[D]`; irrelevant to text-only runtime settings.

---

## 2. What bmoe 0.59.0 documents on this hardware

All defaults below were read from the installed 0.59.0 binary's own parameter table
(`bmoe-cli --describe-params`) `[M]`, and the behaviour from bmoe's docs.

### 2.1 Shipped defaults that matter

| Flag | 0.59.0 default | What the engine says it does |
|---|---:|---|
| `--cache-mb` | `0` in the CLI; `auto` with streaming on in `bmoe-server` | Experts kept in RAM. Below one token cycle it only churns. |
| `--cache-ceil-mb` | `0` (uncapped) | Caps `auto` or a plan-sized cache. Use it; uncapped `auto` over-asks. |
| `--cache-half-life` | `8` | Decayed-frequency eviction. `0` is plain LRU. |
| `--cache-prefill-cold` | on | Long prompts enter at the drop end, so they do not flush the cache. |
| `--cache-brake` | on | Halves the cache when the system takes it back mid-run. |
| `--cache-pin` | on | Locks cached experts so the system cannot swap or compress them. |
| `--cache-discard` | on | Offers cache pages to the kernel to *drop* rather than swap. |
| `--io-threads` | `4` | Parallel expert reads. |
| `--overlap` | off in the CLI, **on in `bmoe-server`** | Issues next reads while the current layer computes. |
| `--ubatch` | `0` (context, up to 8192) | Widest prompt graph. Smaller frees RAM for the cache, slows prompt reads. |
| `--threads` | `4` | Compute threads. |
| `--ctx-checkpoints` | `8` | Saved non-trimmable states for hybrid models. |
| `--cache-type-k/-v` | `q8_0` / `q8_0` | Attention KV type. `f16` is lossless. |
| `--dense-weights` | `anon` | `mmap`, `warm`, `anon` or `pinned`. |
| `--prefetch` | `0` | Temporal prefetch, needs a cache. |

### 2.2 Cache sizing and eviction

- `--cache-mb` is "the dominant throughput lever" `[D]` ([cache-sizing.md](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/cache-sizing.md) § Expert cache sizing).
- Below one token cycle, plain LRU's hit rate goes to **exactly 0 %**, not "low"; the default
  decayed-frequency policy degrades gently instead `[D]` (same doc § The cliff).
- The default eviction halves each use's weight after `--cache-half-life` tokens; half-lives of
  **4 to 16 behave alike**, while 32 and 64 lose to LRU above the cycle on Qwen `[D]`
  (same doc § The eviction policy). Locally, half-life `0` measured **4.5 tok/s / 51 % overall hit**
  against **4.7 tok/s / 54 %** at the default 8 `[M]` (`iq3_halflife0.log` vs
  `iq3_full128k_ub512.log`).
- `auto` sizes once from `MemAvailable`, which counts the model's own mapped weights as free, so it
  over-asks; `--cache-ceil-mb` is the documented bound `[D]` (same doc § What it does).

### 2.3 Under memory pressure: discard, pin, brake

- On macOS the cache is *offered* to the kernel as a volatile purgeable object (`--cache-discard`,
  on) rather than locked `[D]` (cache-sizing.md § Offered, not pinned). Measured on the same 16 GB
  Mac: offered cache ran 18.9 / 17.9 / 14.9 tok/s with **0 bytes swapped**, against pinned
  16.2 / 14.5 / 16.8 tok/s with ~1 GB swapped and ~1 GB written per run `[D]`.
- A dropped expert is a miss and is **read again from the model file**; the budget follows what the
  kernel lets the cache keep, down and back up `[D]` (same doc).
- `--cache-brake` halves an unaffordable cache on a stalled token with cache pages gone, never
  below one token's working set `[D]` ([pressure.md](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/pressure.md) § The brake). Measured on a 16 GB desktop:
  5.99 tok/s brake-off vs 7.49 tok/s brake-on with a 6000 MiB unpinned cache `[D]`.
- "A budget the device refuses does not go unused - it starts a war" `[D]` (pressure.md). The
  documented answer is to shrink the ask, not to restore stolen pages.

### 2.4 I/O, overlap, ubatch, threads, context

- `--io-threads`: 4 lanes roughly tripled bandwidth on UFS 4.x, but the engine's own measurements
  put saturation at **two lanes** on its test device `[D]` ([moe-streaming.md](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/moe-streaming.md) § Parallel reads).
- Compute threads show a U-shape: **4 measured optimal**, 8 regressed badly because ggml spin-waits
  contend with synchronous reads `[D]` (same section). Locally `-t 8` measured 2.9 tok/s against
  3.7 at `-t 4` on the Q4 quant `[M]` (existing `nemochonk-settings-research.md`).
- `--overlap` is byte-identical and on in `bmoe-server` `[D]` ([settings.md](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/settings.md) § Streaming).
- `--ubatch`: its compute buffers come out of the memory the expert cache would get, and **decode is
  unaffected** `[D]` (settings.md). A wider graph reads a prompt faster; a narrower one leaves more
  for the cache.
- `--ctx-size`: "A larger context takes RAM from the expert cache" `[M]` (0.59.0 parameter help).
- `--ctx-checkpoints`: each checkpoint is the size of the non-trimmable state; for this model that
  is the 54.19 MiB recurrent state per checkpoint `[M]` (`llama_memory_recurrent: size = 54.19 MiB`)
  and `[D]` ([session.md](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/session.md) § Context checkpoints).
  Eight checkpoints can hold ~434 MiB.
- `--dense-weights pinned` is the reclaim-exempt choice on macOS `[D]`; `anon` is the default and
  the right answer when the dense set is actively being lost to reclaim `[D]` (pressure.md).
- `--row-stream` serves row-gathered dense tables (the embedding is the pure case) from flash in a
  bounded window; it removes the table from the resident dense set entirely, and expert bytes / hit
  rate / re-reads are documented as identical in its tests `[D]` ([row-gathered-tables.md](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/row-gathered-tables.md)).

### 2.5 KV cache type

bmoe's own words:

> "The KV cache's type is the one lossy default, and it is the engine's, not the plan's: `q8_0`
> unless the caller says otherwise." `[D]` ([hardware-planning.md](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/hardware-planning.md))

and

> "The KV cache is `q8_0` by default (`--cache-type-k` / `--cache-type-v`): that changes the output
> against llama.cpp's `f16`, for streamed and resident runs alike, and not what streaming produces."
> `[D]` ([moe-streaming.md](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/moe-streaming.md))

The 0.59.0 help adds: `q8_0` takes half of f16's memory, `f16` is lossless, and a quantized **V**
needs flash attention `[M]`.

---

## 3. What llama.cpp says about KV quantization on a hybrid model

### 3.1 The hybrid state is two memories, and only one is the KV cache

llama.cpp's hybrid memory module constructs a `llama_kv_cache` for the attention layers and a
separate `llama_memory_recurrent` for the recurrent/SSM layers `[S]`
([`src/llama-memory-hybrid.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-memory-hybrid.cpp),
constructor and `state_write`/`state_read`). The KV cache receives `type_k` / `type_v`; the
recurrent memory does not `[S]` (its constructor takes only state sizes and sequence counts).

For this model the split is 8 attention layers out of 40 `[M]` (eight non-zero `head_count_kv`
entries), with a fixed 54.19 MiB recurrent state `[M]`
(`llama_memory_recurrent: size = 54.19 MiB (1 cells, 40 layers, 1 seqs 0 rs_seq)`).

**Consequence:** `--cache-type-k/-v` quantizes only the attention KV of those 8 layers. It does
**not** quantize the SSM/recurrent state `[S]`/`[I]`. So on this model the KV-type knob has a
much smaller quality surface than on a fully-attentive model - but it is not zero, because the
attention layers still feed every later layer.

### 3.2 q8_0 vs q4_0

- `q8_0` is an 8-bit block quant (block 32); `q4_0` is 4-bit `[S]` (ggml type definitions). At the
  same token count `q4_0` stores roughly half the bytes of `q8_0` `[A]`.
- `q8_0` K/V is bmoe's default and is described as half of f16 `[D]`; f16 is the lossless reference.
  bmoe explicitly calls `q8_0` a *lossy* default `[D]`.
- A quantized **V** cache requires Flash Attention; with `-fa auto` llama.cpp turns FA on and logs
  it, with FA explicitly off it refuses `[S]` ([`src/llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-context.cpp), the `quantized V cache` checks).
- **Quality:** `q4_0` has strictly less precision than `q8_0`, so its expected quality loss is
  larger `[I]`. No publisher-published perplexity/KLD number for `q4_0` KV on *this* model was
  found. Treat any claim of "q4 KV is free" as unproven here `[X]`.
- **Memory:** at 128K this model's attention + indexer KV is ~680 MiB at q8_0 `[A]` (from the
  measured 8192-token buffer sizes in the existing `nemochonk-settings-research.md`, scaling
  linearly because `n_swa = 0`). Dropping both K and V to `q4_0` would save roughly half of the
  attention portion, on the order of 300-400 MiB `[A]`. That is under 10 % of a 4096 MiB expert
  cache.

**Verdict:** keep `q8_0` K/V. `q4_0` KV buys at most a few hundred MiB at 128K, while stacking more
loss on a 92.19 %-top-1 weight quant `[I]`. Test it only if a memory ceiling forces it, and
evaluate output quality on the real task before keeping it `[X]`.

### 3.3 Why speculative decoding fails here

Rejecting a draft requires rewinding both memories. The recurrent memory keeps rollback snapshots
when `n_rs_seq > 0`, and llama.cpp documents that a model either supports recurrent partial
rollback or clamps the request `[S]` ([`src/llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-context.cpp) around the `n_rs_seq` check;
[`src/llama-memory-recurrent.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-memory-recurrent.cpp) `seq_rm`). The local `--ngram` run failed with
"failed to roll back the rejected draft tokens from the KV cache" `[M]`. `--mtp` belongs to the
same self-speculative loop and carries the same snapshot cost `[D]` ([ngram.md](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/ngram.md)); with no MTP sidecar present,
there is nothing to test.

---

## 4. The ~74-77 experts/token re-read problem

### 4.1 What is documented

- Under memory pressure the kernel drops offered cache entries. A dropped entry is a miss and is
  read again from the model file; the budget falls by each drop and climbs back only after a quiet
  window `[D]` (cache-sizing.md § Offered, not pinned).
- The brake exists precisely because a budget the machine will not concede causes stalls and
  reclaim churn; halving it is the documented response `[D]` (pressure.md § The brake).
- Pinning the cache instead (`--no-cache-discard`) stops drops but moves the pressure to swap:
  ~1 GB written per run measured on this class of machine `[D]` (cache-sizing.md).

### 4.2 What is measured here

The local runs report 364-570 experts dropped by the system and **74-77 experts/token re-read**
that the cache had already paid for `[M]` (recorded in the existing
`nemochonk-settings-research.md` § IQ3_XXS follow-ups, from CLI runs). At 10 routed experts over
28 MoE layers that is 280 routed slots/token, so about 26-27 % of routed slots are being re-read `[A]`.

### 4.3 What it costs, arithmetically

- The log reports 35,519 MiB of expert pages handed back across 28 x 512 experts `[M]`
  (`expert pages: 35519 MiB of the model's mapping handed back`), i.e. ~2.48 MiB per expert `[A]`.
- 75 re-read experts/token x 2.48 MiB = **~186 MiB/token** `[A]`.
- At the measured 3.5 GB/s `[M]` that is ~53 ms/token `[A]`.
- Decode costs 127.6 ms/token of compute `[M]` and runs at 4.7 tok/s, i.e. ~213 ms/token wall `[A]`.
  Eliminating all re-reads would leave ~160 ms/token (~6.2 tok/s) if I/O is serial, or the
  compute ceiling ~7.8 tok/s if overlap hides the rest `[A]`/`[X]`. Treat 6-7 tok/s as an
  optimistic upper bound, not a prediction: some of those experts would miss anyway.

### 4.4 How to reduce it

The documented mechanism says to reduce the *ask* so the kernel stops dropping entries `[D]`:

1. Shrink total footprint: context, checkpoints, ubatch, row-streamed embedding, KV type.
2. Choose a cache budget the machine actually keeps. A larger budget that is dropped is not a
   larger cache; the 6144 MiB run reached only 4674 MiB resident and compressed/swapped 3669 MiB `[M]`.
3. Keep `--cache-discard` and `--cache-brake` on; do not pin a cache into swap on an SSD.
4. Remove external pressure (other apps, builds, browser tabs) before spending quality on lossy
   expert levers.

---

## 5. Local measurements on this machine

All from `~/models/gguf/nemochonk-bench/iq3_*.log`, greedy, `--ctx-size 131072`, Q8_0 K/V,
`--cache-mb 4096` unless noted, `--auto --overlap`, 4 threads.

| Run | Prompt | Prefill | Decode | Decode hit | Overall hit | Experts read | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline, ubatch 512 | 3802 | 58 tok/s | 4.7 tok/s | 61 % @ 4096 MiB | 54 % | 35,641 MiB | 127.6 ms compute, 3499.7 MiB/s |
| cache 6144 | 249 | 24 tok/s | **4.8 tok/s** | **63 % @ 4674 MiB** | 56 % | 34,239 MiB | 3669 MiB compressed/swap |
| half-life 0 (LRU) | 249 | 23 tok/s | 4.5 tok/s | 58 % @ 3683 MiB | 51 % | 38,687 MiB | worse |
| prefetch 2 | 249 | 23 tok/s | 4.8 tok/s | 57 % @ 4096 MiB | 54 % | 36,398 MiB | neutral vs base_q |
| baseline short (base_q) | 249 | 23 tok/s | 4.8 tok/s | 57 % @ 4096 MiB | 54 % | 36,456 MiB | 121.9 ms compute |

The 6144 MiB run is a **marginal** win (+0.1 tok/s, +2 points decode hit) bought with 2 GB more
compressed/swap. It is not yet a recommendation; re-run it on an idle machine with swap measured.

---

## 6. Ranked settings worth testing

Ordered by expected gain per risk on this machine, with the current baseline as rank-0:
`--ctx-size 131072 --ubatch 512 --cache-mb 4096 --cache-type-k q8_0 --cache-type-v q8_0
--threads 4 --io-threads 4 --overlap --auto`.

| Rank | Flag and value | Expected effect | Source | Confidence |
|---:|---|---|---|---|
| 1 | `--ctx-size 32768` (agents) or `16384` (chat), down from 131072 | Frees ~0.5 GiB of KV + indexer and compute buffers at q8_0; fewer dropped cache entries, faster prefill. Loses long-document reach. | `[D]` larger context takes RAM from cache (0.59.0 help); `[A]` KV table in §5 of existing research; `[I]` fewer drops | High on memory, medium on tok/s |
| 2 | `--ctx-checkpoints 2` (from 8) | Frees ~6 x 54.19 MiB = **~325 MiB** of non-trimmable state; multi-turn prefix reuse still works from two checkpoints. | `[M]` 54.19 MiB/checkpoint; `[D]` session.md; `[A]` | High on memory, medium on speed |
| 3 | `--cache-mb` sweep `3072 / 4096 / 5120 / 6144` with `--cache-ceil-mb` when using `auto` | Finds the largest budget the OS actually keeps. 6144 measured +2 points decode hit but +2 GB swap; 3072 may drop fewer entries. | `[D]` dominant lever, ceiling; `[M]` 6144, 4096, 3072-on-Q4 | Medium |
| 4 | `--row-stream` (window `--row-stream-mb 64`) | Removes the ~816 MiB embedding table from the resident dense set, giving that RAM to the expert cache; documented expert bytes/hit rate unchanged. | `[D]` row-gathered-tables.md; `[A]` embedding size in existing plan | Medium (off by default until long runs) |
| 5 | `--ubatch 512` (keep) or test `256` | 256 frees ~190 MiB of compute buffer for the cache; prefill gets slower, decode is unaffected. | `[D]` settings.md; `[A]` 382 MiB at 512 from plan | Medium |
| 6 | `--io-threads 2` (test against 4) | Same flash bandwidth with fewer lanes contending with 4 compute threads; engine docs put saturation at 2 lanes. | `[D]` moe-streaming.md; `[M]` 4 lanes at 3.5 GB/s | Low-medium |
| 7 | `--cache-half-life 4` (test against 8) | Docs say 4-16 behave alike; only worth a short A/B. Half-life 0 already measured worse. | `[D]` cache-sizing.md; `[M]` half-life 0 | Low |
| 8 | `--dense-weights anon` (A/B against the auto-chosen `pinned`) | Unpins ~3.4 GiB; the kernel can compress dense pages instead of dropping cache entries. Could raise cache hit, could slow compute. | `[D]` pressure.md; `[M]` `dense-weights=pinned` in logs | Low-medium, speculative |
| 9 | `--cache-type-v q4_0` (keep K `q8_0`), FA on | Saves ~170 MiB at 128K; more at 32K is negligible. Quality risk on an already 3-bit model. | `[S]` V quant needs FA; `[D]` KV is a lossy default; `[A]` | Low, quality-gated |
| 10 | `--no-cache-discard` (pinned cache), short A/B only | Stops drops/re-reads, but measured ~1 GB SSD writes per run and no speed win over offered. | `[D]` cache-sizing.md | Low; not for long use |
| 11 | `--drop-cold-experts 0.75` or `--n-expert-used 9` | Cuts reads directly, but lossy; on a 92.19 % top-1 quant, evaluate on the real task first. | `[D]` lossy, not reproducible / reproducible | Low; quality-gated |
| 12 | `--threads-batch 8` (prefill only) | May speed prompt reading; 8 compute threads already regressed decode badly, so keep `--threads 4`. | `[D]` `-tb` separate; `[M]` `-t 8` regression | Low |
| - | `--prefetch 2` | Measured neutral on IQ3 (same hit rate and same experts read). Skip. | `[M]` | Already tested |
| - | `--ngram` / `--mtp` | Fails or is unavailable: hybrid recurrent rollback. Skip. | `[M]` failure; `[S]` rollback code | Do not test |

### What to keep at defaults

| Flag | Value | Why |
|---|---|---|
| `--cache-discard` | on | Offered cache measured 0 swap vs ~1 GB/run pinned `[D]` |
| `--cache-brake` | on | Documented protection when the machine takes cache back `[D]` |
| `--cache-prefill-cold` | on | Halved long-prompt reads on the Mac `[D]` |
| `--cache-pin` | on (default) | Where discard is supported, discard is the effective policy `[D]` |
| `--overlap` | on | Server default; byte-identical `[D]` |
| `--threads` | 4 | Measured optimum; 8 regressed `[D]`/`[M]` |
| Direct I/O | on | Default; macOS uses `F_NOCACHE` `[D]` |
| `--release-mmap` | off | A Windows lever; not a macOS win `[D]` |
| `--cache-type-k/-v` | `q8_0` | bmoe's lossy default, but the safest practical point until a q4_0 quality run exists `[D]`/`[I]` |

---

## 7. A concrete starting command

```bash
MODEL=~/models/gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS/NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf

bmoe-server -m "$MODEL" \
  --ctx-size 32768 \
  --ubatch 512 \
  --threads 4 --threads-batch 4 \
  --io-threads 4 \
  --cache-mb 4096 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --ctx-checkpoints 2 \
  --row-stream --row-stream-mb 64 \
  --overlap \
  --temp 1.0 --top-p 1.0 --top-k 0 \
  --think --reasoning-effort high
```

Use `--ctx-size 131072` only when the long-context task needs it; that is the configuration the
numbers in §5 were measured at. `min_p 0.005` is the publisher's setting but is not exposed by
bmoe-cli 0.59.0 `[M]`; send it in the API request if the server accepts it.

---

## 8. Uncertainty register

| Claim | Status |
|---|---|
| IQ3_XXS is 92.19 % top-1 / 0.0418 KLD vs Q8 | **Documented** by Unsloth |
| 3-bit is meant for 48-64 GB machines | **Documented** by Unsloth |
| Sampling temp 1.0 / top-p 1.0 / min-p 0.005 | **Documented** by Mistral |
| KV quant only touches the 8 attention layers, not SSM state | **Source-read** in llama.cpp; the exact layer split is from GGUF metadata |
| q8_0 KV is lossy vs f16 | **Documented** by bmoe |
| q4_0 KV is worse than q8_0 | **Inferred** from bit width; no primary perplexity number for this model |
| Context/checkpoint cuts raise decode hit rate | **Inferred** from the memory ledger and the drop mechanism; not measured as a pair here |
| 6144 MiB cache beats 4096 | **Measured marginal** (+0.1 tok/s, +2 points decode hit) with more swap |
| Half-life 8 beats 0 | **Measured** (4.7 vs 4.5 tok/s, 54 % vs 51 %) |
| `--prefetch 2` is neutral | **Measured** (same hit rate, same experts read) |
| Removing all 74-77 re-reads reaches 6-7 tok/s | **Arithmetic, speculative upper bound** |
| `--ngram`/`--mtp` can work | **Refuted** by the rollback failure and the hybrid memory code |

---

## 9. Sources

**Model publishers**
- Mistral AI, `mistralai/NemoChonk-Nano-95B-A7B-Preview`: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview (Specifications, Usage Guidelines, Model Provenance)
- Unsloth, `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`: https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF
- Unsloth, "Mistral 5 Nano (NemoChonk 95B) - How to Run Locally": https://unsloth.ai/docs/models/mistral-5-nemochonk (Usage Guide, Recommended Settings, GGUF KLD Benchmarks)

**bmoe (BigMoeOnEdge) 0.59.0**
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/cache-sizing.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/pressure.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/settings.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/moe-streaming.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/prefetch.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/ngram.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/hardware-planning.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/session.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/row-gathered-tables.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/platforms.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/limitations.md
- Installed `bmoe-cli --describe-params` (0.59.0 parameter schema)

**llama.cpp**
- `src/llama-context.cpp` (quantized V requires Flash Attention; recurrent rollback): https://github.com/ggml-org/llama.cpp/blob/master/src/llama-context.cpp
- `src/llama-kv-cache.cpp`: https://github.com/ggml-org/llama.cpp/blob/master/src/llama-kv-cache.cpp
- `src/llama-memory-hybrid.cpp`: https://github.com/ggml-org/llama.cpp/blob/master/src/llama-memory-hybrid.cpp
- `src/llama-memory-recurrent.cpp`: https://github.com/ggml-org/llama.cpp/blob/master/src/llama-memory-recurrent.cpp
- `common/arg.cpp` (`-ctk`/`-ctv`, `-fa`, batch and thread options): https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp

**Local artifacts (read-only)**
- `~/models/gguf/nemochonk-bench/iq3_full128k_ub512.log`, `iq3_cache6144.log`, `iq3_halflife0.log`, `iq3_var_base_q.log`, `iq3_var_prefetch2.log`
- `~/models/gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS/` (single GGUF, 39 GiB)
- `docs/research/nemochonk-settings-research.md` (earlier Q4_K_XL and IQ3_XXS notes in this repo)

## Local tuning sweep (IQ3_XXS, 128k ctx, 249-token prompt, 128 tokens, greedy)

Baseline: 4.8 tok/s, 57% decode hits, 36.5 GiB experts read, 1.7 GiB compressed/swap.

| Setting | Gen tok/s | Decode hit | Experts read | Verdict |
|---|---|---|---|---|
| baseline | 4.8 | 57% | 36.5 GiB | - |
| `--prefetch 2` | 4.8 | 57% | 36.4 GiB | neutral |
| `--cache-mb 6144` | 4.8 | 63% | 34.2 GiB | no speed gain, 3.7 GiB compressed/swap |
| `--cache-half-life 0` (LRU) | 4.5 | 58% | 38.7 GiB | worse; keep default 8 |
| `--cache-type-k/v q4_0` | 3.8 | 63% | 35.1 GiB | worse (compute 185 ms/token); keep q8_0 |
| `--ubatch 512` | 2.4 | 58% | 37.8 GiB | much worse; keep default |
| `--ctx-checkpoints 2` | 1.7 | 37% | 50.4 GiB | much worse (resident cache fell to 1972 MiB); keep default 8 |

Nothing beat the default config so far: 4096 MiB cache, Q8_0 KV, default ubatch, 4 threads, 4 I/O lanes.
