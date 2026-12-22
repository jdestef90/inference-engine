# NemoChonk Nano 95B A7B (Q4_K_XL) on bmoe-server, 16 GB M1 Mac mini

**Scope.** Recommended runtime settings for `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`
(`UD-Q4_K_XL`) under `bmoe-server` 0.59.0 on a 16 GB Apple M1 Mac mini. Every claim is
cited to a primary source (publisher card, engine documentation, engine/library source code,
or a local measurement artifact). Where a number is derived or guessed, it is labelled.

**Evidence labels used below**

| Label | Meaning |
|---|---|
| `[D]` | Documented by the model publisher or the engine/library's own docs |
| `[S]` | Read from engine/library source code |
| `[M]` | Measured on this machine (local log, plan output, or recorded knobs) |
| `[A]` | Arithmetic on primary numbers (the inputs are cited) |
| `[I]` | Inference from primary facts, not itself measured |
| `[X]` | Speculation / untested on this model and machine |

---

## 1. What the model publisher actually specifies

### 1.1 Specs

| Fact | Value | Source |
|---|---|---|
| Total / active parameters | 95.2 B / 6.7 B | `[D]` [Mistral model card § Specifications](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| Context window | 1,048,576 tokens | `[D]` [Mistral card § Specifications](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview); GGUF metadata `nemochonk.context_length = 1048576` `[M]` (`bench_server.log:47`) |
| Routed experts / used / shared | 512 / **10** / 1 | `[D]` [Mistral card § Model Provenance](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ("512 routed experts (top-10) plus a shared expert"); GGUF metadata `expert_count=512, expert_used_count=10, expert_shared_count=1` `[M]` (`bench_server.log:56-58`) |
| Architecture | 40 blocks; 8 have KV attention, the rest run the linear-attention/SSM path; hybrid GDP linear-attention | `[D]` [Mistral card § Model Provenance](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview); GGUF `block_count=40`, `head_count_kv` has exactly eight non-zero entries, `ssm.state_size=128` `[M]` (`bench_server.log:49,53`); recurrent-state buffer 54.19 MiB across 40 layers `[M]` (`bench_server.log:600`); the 8/32 split is `[I]` from the eight non-zero KV entries |
| Vocabulary | 262,144 (n4-v6 tokenizer) | `[D]` [Mistral card § Specifications](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview); GGUF `vocab_size=262144` `[M]` (`bench_server.log:48`) |
| Native precision | MXFP4 | `[D]` [Mistral card § Specifications](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| License | Mistral 5 Ecosystem Open-Weight License | `[D]` [Mistral card § License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |

> **Correction to the framing in the request.** The primary sources say **10 routed experts
> plus 1 shared expert per token**, and **6.7 B active parameters** - not 8 experts and ~7 B.
> The GGUF metadata is explicit (`expert_used_count = 10`) `[M]` (`bench_server.log:57`), and
> Mistral's card says "top-10" `[D]`. Settings that assume 8 (for example `--n-expert-used 8`)
> would change the model's output, not just its speed.

### 1.2 Context, KV cache and sampling guidance

- **Context:** 1M tokens is the trained and advertised window `[D]` ([Mistral card § Specifications](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview); [Unsloth guide § Recommended Settings](https://unsloth.ai/docs/models/mistral-5-nemochonk)). Neither publisher states a KV-cache size or a recommended KV-cache type for GGUF/llama.cpp. That is a gap, not a recommendation.
- **Sampling:** `temperature=1.0`, `top_p=1.0`, `min_p=0.005` `[D]` ([Mistral card § Usage Guidelines](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview); repeated in [Unsloth guide § Recommended Settings](https://unsloth.ai/docs/models/mistral-5-nemochonk)). Unsloth's llama.cpp example also passes `--top-k 0` (top-k disabled) `[D]` ([Unsloth guide § Run Mistral NemoChonk in llama.cpp](https://unsloth.ai/docs/models/mistral-5-nemochonk)).
- **Reasoning effort:** `low` / `high` / `max`, default `high` `[D]` ([Mistral card § Specifications](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)). The GGUF's own chat template confirms `reasoning_effort | default('high', true)` and raises on anything but low/high/max `[M]` (chat template in the GGUF metadata).
- **MTP:** the checkpoint was trained with multi-token prediction, and Unsloth ships a separate 3.53 GB Q8_0 MTP sidecar for speculative decoding `[D]` ([Mistral card § Model Provenance](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview); [Unsloth guide § Recommended Settings](https://unsloth.ai/docs/models/mistral-5-nemochonk)). That sidecar is **not** in the local model directory, so MTP is unavailable here unless it is downloaded.
- **NVIDIA docs:** NVIDIA is named only as co-pretraining partner ("jointly pretrained with NVIDIA through the Nemotron Coalition") `[D]` ([Mistral card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)). A search of the Hugging Face model index for "NemoChonk" on 2026-12-22 returned no `nvidia/...` model card `[M]`; no separate NVIDIA runtime guidance was found.

### 1.3 Expected quality and performance

- **Quality of this quant:** Unsloth measures `UD-Q4_K_XL` at **98.28 % average top-1 agreement** and **0.0016 average KLD** against its lossless `UD-Q8_K_XL`, including 98.0 % top-1 at 32K and 99.0 % at 128K long context `[D]` ([Unsloth guide § GGUF KLD Benchmarks](https://unsloth.ai/docs/models/mistral-5-nemochonk)). Unsloth also states `UD-Q4_K_XL` keeps the original MXFP4 experts losslessly and stores the rest in Q8_0 `[D]` ([Unsloth guide § Recommended Settings](https://unsloth.ai/docs/models/mistral-5-nemochonk)). Quality is therefore not the limiting factor here; speed and memory are.
- **Publisher memory guidance:** Unsloth recommends **64 GB** for 4-bit and **32 GB** for 2-bit `[D]` ([Unsloth guide § Usage Guide](https://unsloth.ai/docs/models/mistral-5-nemochonk)). A 16 GB machine is below both, so streaming is mandatory - which is exactly what bmoe does.
- **Publisher speed claims:** 172 tok/s on an RTX 5090 via Unsloth Desktop `[D]` ([Unsloth model card](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)); this says nothing about an M1.
- **Benchmark scores:** Artificial Analysis Intelligence Index 35.6 (Mistral card) / 35.7 (Unsloth card) at max effort `[D]` ([Mistral card § Benchmarks](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview); [Unsloth model card § Benchmarks](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)). These are quality references, not local throughput.

---

## 2. What bmoe documents for low-RAM streaming (Apple Silicon included)

### 2.1 Streaming and the model

- bmoe streams any MoE model llama.cpp loads, by reading the expert layout from the file rather than from an architecture list `[D]` ([bmoe `docs/which-models-stream.md` § The rule](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/which-models-stream.md)).
- NemoChonk "loads, with no byte-identity gate yet" `[D]` ([bmoe `docs/seam.md` § Upstream changes](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/seam.md)). The streaming path is designed to be lossless, but this architecture has not been gated byte-for-byte. Treat small output differences across configurations as possible until gated.
- Streaming is for a model larger than RAM; a model that fits should run resident `[D]` ([bmoe `docs/limitations.md` § Limitations](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/limitations.md)). This one is 53.4 GB against 16 GB.

### 2.2 Expert cache (`--cache-mb`) - the dominant lever

- "The expert cache budget (`--cache-mb`) is the dominant throughput lever" `[D]` ([bmoe `docs/cache-sizing.md` § Expert cache sizing](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/cache-sizing.md)).
- Below one token cycle, LRU hit rate goes to exactly 0 %, not "low"; under the default decayed-frequency eviction the falloff is gentler. The engine records the worst-case cycle as `cache_cycle_mb` and warns when the budget is below it `[D]` ([bmoe `docs/cache-sizing.md` § The cliff](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/cache-sizing.md)).
- `--cache-mb auto` sizes once at load from `MemAvailable`, which over-reports because it counts the model's own mmap'd weights as free; the docs explicitly say to bound it with `--cache-ceil-mb` `[D]` ([bmoe `docs/cache-sizing.md` § What it does](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/cache-sizing.md)).
- The default eviction is decayed frequency with `--cache-half-life 8`; it beats LRU below one cycle and loses to it only in some above-cycle cases `[D]` ([bmoe `docs/cache-sizing.md` § The eviction policy](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/cache-sizing.md)).

### 2.3 Pinning, offering, brake

- A compressed cache is not a cache: on macOS the engine pins with `mlock` (`--cache-pin`, on by default) or, where supported, *offers* pages to the kernel as purgeable objects (`--cache-discard`, on by default; Darwin uses a volatile purgeable object) `[D]` ([bmoe `docs/cache-sizing.md` § Pinning](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/cache-sizing.md), § Offered, not pinned).
- On a 16 GB Mac, offered cache measured 18.9 / 17.9 / 14.9 tok/s with **0 bytes swapped**, against pinned 16.2 / 14.5 / 16.8 tok/s with ~1 GB swapped and ~1 GB written per run `[D]` ([bmoe `docs/cache-sizing.md` § Offered, not pinned](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/cache-sizing.md)). Offered is at least as fast and avoids SSD writes.
- `--cache-brake` (on) halves the cache when the system starts taking pages back, never below one token cycle `[D]` ([bmoe `docs/pressure.md` § The brake](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/pressure.md)).

### 2.4 I/O, prefetch, overlap, ubatch, threads

- `--io-threads` reads expert slices in parallel; 4 lanes roughly tripled bandwidth on UFS 4.x, while this engine's own measurements put saturation at **two lanes** on its test device `[D]` ([bmoe `docs/moe-streaming.md` § Parallel reads](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/moe-streaming.md); [bmoe `docs/settings.md` § Streaming](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/settings.md)).
- Compute threads show a U-shape: 4 measured optimal, 8 regressed badly on the phone because ggml spin-waits contend with synchronous reads `[D]` ([bmoe `docs/moe-streaming.md` § Parallel reads](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/moe-streaming.md)).
- Temporal prefetch (`--prefetch K`) bets the next token reuses the previous token's experts. The measured predictor was only 38.0 % on Qwen, 35.7 % on Gemma and 17.9 % on gpt-oss; on gpt-oss `--prefetch 1` was a **2x slowdown** with no hit gain. It stays off by default and has not been re-measured on top-6+ models `[D]` ([bmoe `docs/prefetch.md` § Temporal prefetch](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/prefetch.md)).
- `--overlap` issues the next reads while the current layer computes. It is byte-identical, needs bmoe's small llama.cpp hook, is off in the CLI and **on in `bmoe-server`**; `--auto` settles it by measurement `[D]` ([bmoe `docs/settings.md` § Streaming](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/settings.md)).
- `--ubatch` is the widest graph a prompt is computed in; its compute buffers come out of the memory the expert cache would get, and decode is unaffected `[D]` ([bmoe `docs/settings.md` § Streaming](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/settings.md)).
- A prompt of 32+ tokens is admitted at the cold end of the cache so it does not flush what was resident; on the Mac this "halved what long prompts read" `[D]` ([bmoe `docs/settings.md` § Streaming](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/settings.md)). Keep it on.

### 2.5 Dense weights, mmap, macOS direct I/O

- `--dense-weights` is `mmap`, `warm`, `anon` (default) or `pinned`; `pinned` is the reclaim-exempt choice on macOS and Android `[D]` ([bmoe `docs/settings.md` § Streaming](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/settings.md)).
- On macOS "O_DIRECT" is really `fcntl(F_NOCACHE)`: a caching hint, not an I/O mode. On an external volume, uncached decode measured 0.94 vs 0.61 tok/s buffered (+56 %, non-overlapping ranges, identical bytes) `[D]` ([bmoe `docs/limitations.md` § Limitations](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/limitations.md)). On the internal SSD the gap was small (6.66/6.97 vs 6.54/6.46 tok/s on Qwen3.6-35B-A3B) `[D]` (same section).
- `--release-mmap` is a Windows win (+46 % there) and is not worth it on macOS; `--auto` keeps it off where a table stays mapped `[D]` ([bmoe `docs/settings.md` § Streaming](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/settings.md)).
- **`--no-mmap` and `--mlock` are not in the 0.59.0 parameter table** `[M]` (`bmoe-cli --describe-params`: no such keys). Their roles are covered by `--dense-weights mmap|anon|pinned` and `--release-mmap`.

### 2.6 Server defaults

`bmoe-server` starts from: expert cache `auto`, overlap on, chat template on, **4096-token context**, 1024 tokens to generate `[D]` ([bmoe `docs/settings.md` § Settings reference](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/settings.md)). The 4096 context is below what an agent needs; raise it deliberately (section 6).

---

## 3. What llama.cpp documents for the knobs

- **Batch sizes:** `n_batch = 2048` (logical) and `n_ubatch = 512` (physical) are the library defaults `[S]` ([`common/common.h` L489-L490](https://github.com/ggml-org/llama.cpp/blob/master/common/common.h)). `-b/--batch-size` is the logical maximum and `-ub/--ubatch-size` the physical maximum `[S]` ([`common/arg.cpp` L1710-L1723](https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp)).
- **Why ubatch matters for MoE:** a prompt uploads/streams the experts it uses once per ubatch, so a larger ubatch reads a prompt faster, but its compute buffers take memory from the cache `[D]` ([llama.cpp `docs/moe-cache.md` § Picking the arguments](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)).
- **KV quantization:** a quantized **V** cache requires Flash Attention; llama.cpp throws `"quantized V cache was requested, but this requires Flash Attention"` `[S]` ([`src/llama-context.cpp` L670-L672](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-context.cpp)). K quantization does not carry that requirement in the same check.
- **Flash Attention:** `-fa` takes `on|off|auto` (default auto) `[S]` ([`common/arg.cpp` L1843-L1852](https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp)). On macOS, Metal is enabled by default in the build `[D]` ([llama.cpp `docs/build.md` § Metal Build](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)).
- **Thread count on Apple silicon:** the default thread count is `common_cpu_get_num_math()`, which on Apple reads `hw.perflevel0.physicalcpu` - the **performance-core** count - falling back to `hw.physicalcpu` `[S]` ([`common/common.cpp` L108-L121](https://github.com/ggml-org/llama.cpp/blob/master/common/common.cpp), L206-L250). On this M1 that is **4** (`sysctl hw.perflevel0.physicalcpu` = 4, `hw.perflevel1.physicalcpu` = 4) `[M]`. llama.cpp deliberately does not default to all 8 cores.
- **`-t` / `-tb`:** `-t` is generation threads; `-tb` is batch/prompt threads and defaults to the same as `-t` `[S]` ([`common/arg.cpp` L1556-L1576](https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp)).

---

## 4. This machine and this model, measured

### 4.1 Hardware facts

| Fact | Value | Source |
|---|---|---|
| RAM | 16 GiB (17179869184 bytes) | `[M]` `sysctl hw.memsize` |
| CPU | 8 cores, 4 performance + 4 efficiency | `[M]` `sysctl hw.perflevel{0,1}.physicalcpu` |
| GPU wired limit | 14,336 MB | `[M]` `sysctl iogpu.wired_limit_mb` |
| Metal recommended working set | 15,032.39 MB | `[M]` `bench_server.log:21`, `plan.txt` |
| Internal SSD measured at this model's 1632 KiB expert slice | ~3.0 GiB/s at 4 lanes (2 lanes 3.13 GiB/s, 4 lanes 3.01 GiB/s at that size; 3.29 GiB/s at 6528 KiB) | `[M]` `plan.txt` storage lines |

### 4.2 The two recorded benchmark runs (same prompt, 128 tokens, ctx 8192, ubatch 1024, 4 threads, 4 I/O lanes, q8_0 K/V, Flash Attention on)

| Metric | Cache 4096 MiB | Cache 5120 MiB | Source |
|---|---:|---:|---|
| Decode | **3.7 tok/s** | 3.4 tok/s | `[M]` `bench_server.log:636`, `bench_server_5120.log:635` |
| Prompt 3802 tokens | 164.9 s (23 tok/s) | 163.4 s (23 tok/s) | `[M]` same lines |
| Decode compute | 144.0 ms/token | 142.2 ms/token | `[M]` `bench_server.log:634`, `bench_server_5120.log:633` |
| Decode cache hit | 56 % (resident 3532 MiB) | 56 % (resident 3532 MiB) | `[M]` same lines; `5e318abe081e19e2.knobs` |
| Overall cache hit (incl. cold prefill) | 32 % | 32 % | `[M]` `bench_server.log:636` |
| Experts read | 51,806 MiB | 53,757 MiB | `[M]` same lines |
| Flash read rate | 3494 MiB/s | 3490 MiB/s | `[M]` same lines |
| Prompt read | 94,347 MiB | 92,033 MiB | `[M]` same lines |

**Honest caveat on the cache pair:** raising the budget from 4096 to 5120 MiB did **not** help in
these 128-token runs - the cache only reached 3532 MiB resident either way, and the second run was
slightly slower `[M]`. A short run under-fills a larger cache, so this is not evidence that a
larger cache cannot help; it is evidence that a 1 GiB increase is not visible in a 128-token
sample `[I]`.

### 4.3 Reading the decode budget

Assuming the 7 measured windows are 8 tokens each (`--trial-window` default 8), the 22,054 MiB
of flash read is ~394 MiB/token. At 56 % hits that implies ~895 MiB/token demanded
(394 / (1 - 0.56) ≈ 895, matching the plan's 892 MiB token cycle) `[A]` (numbers from
`bench_server.log:634` and `plan.txt`; the per-window token count is an assumption, so treat
this as a consistency check, not a measurement). At 3494 MiB/s that is ~113 ms/token of I/O against
144 ms/token of compute `[A]`; `1 / (0.144 + 0.113) ≈ 3.9 tok/s`, which matches the measured 3.7
`[A]`. If overlap hid the I/O completely, the compute-only ceiling would be `1 / 0.144 ≈ 6.9 tok/s`
`[A]` - that is an upper bound, not a prediction `[X]`.

### 4.4 The `--auto` plan for this model on this machine

Run on 2026-12-22 with `bmoe-cli -m <shard 1> --auto --plan --moe-stream` `[M]` (`plan.txt`).
The machine had only **4882 MiB available** during this run (other work was resident), so the
planner's cache choice is a low-memory choice, not a general recommendation:

- Model: `nemochonk`, 512 experts top-10 over **28 of 40 blocks**; experts **45,696 MiB** streamable; dense set **5,480 MiB** (embedding 816, attention 2206, dense-FFN 1322, output 816, other 34); token cycle **892 MiB** `[M]`.
- Chosen: `--threads 4`, `--io-threads 4`, `o-direct on`, `--ubatch 512`, `--overlap off (unprobed)`, `--cache-mb 0` **because only 552 MiB was left for the cache** (below the 892 MiB cycle) `[M]`.
- Metal: a wide prefill on MTL0 measured 103 GiB/s vs 60 GiB/s on the host, but was **refused on memory** (it would hold ~2075 MiB); decode on MTL0 measured 19 GiB/s vs 31 GiB/s on the host, so decode stays on the CPU `[M]`.
- Dense weights: `anon`, because with 4.6 GB holdable the 4379 MiB dense set could not be pinned alongside the rest `[M]`. On an idle machine the earlier runs pinned 4366 MiB successfully `[M]` (`bench_server.log:621`).

Earlier, when the machine was less loaded, the probe reported **12,821 MiB available** `[M]`
(`bench_server.log:31`), which is the more representative idle figure.

### 4.5 Recorded `--auto` verdicts on this hardware

The per-model knobs files under `~/Library/Application Support/BigMoeOnEdge/routing/` record
thread trials on this same M1: in three separate records, 4 threads beat 8 by **1.40x-1.44x**
`[M]` (`3d4404207249ddd6.knobs`, `71f98b5b50b5346b.knobs`, `edde983397b3b255.knobs`). Other records
show `--auto` choosing cache budgets of roughly **5.0-6.5 GiB** on this machine for other models
`[M]` (same directory). That is direct local evidence for `-t 4` and for a cache in the 5-6.5 GiB
range being what the planner itself picks when memory allows.

---

## 5. Context and KV cache arithmetic for this model

The KV cache exists only on the **8 attention layers**; the other 32 layers hold a fixed
54.19 MiB recurrent state `[M]` (`bench_server.log:595-603`). At 8192 tokens with q8_0 K and V:

- attention KV: 34.00 MiB (K 17 + V 17) `[M]` (`bench_server.log:595`)
- indexer KV: 8.50 MiB (K only) `[M]` (`bench_server.log:603`)
- recurrent state: 54.19 MiB `[M]` (`bench_server.log:600`)

That is ~5.2 MiB per 1K tokens for the attention + indexer caches. Scaling linearly (llama.cpp KV
caches scale with `n_ctx` for non-sliding-window layers `[S]`; this model has `n_swa = 0` `[M]`):

| Context | Attention + indexer KV (q8_0) | Plus recurrent state | f16 K/V variant |
|---:|---:|---:|---:|
| 8,192 | 43 MiB | ~97 MiB | ~139 MiB |
| 16,384 | 85 MiB | ~139 MiB | ~224 MiB |
| 32,768 | 170 MiB | ~224 MiB | ~394 MiB |
| 65,536 | 340 MiB | ~394 MiB | ~734 MiB |
| 131,072 | 680 MiB | ~734 MiB | ~1,414 MiB |
| 1,048,576 | 5,440 MiB | ~5,494 MiB | ~10,934 MiB |

`[A]` from the 8192-token buffer sizes above. The point: **context is cheap on this hybrid model
until it is not** - a 32K context costs ~224 MiB, while the full 1M window costs ~5.4 GiB at q8_0,
which is most of what a 16 GB machine can give a cache. KV quantization saves only tens of MiB at
16K-32K, so it is a quality choice, not a speed lever, at practical contexts.

Add to that the per-context compute buffer: the plan estimates 382 MiB at ubatch 512 and 1525 MiB
at a 2048-wide graph `[M]` (`plan.txt`), and the 1024-ubatch run logged a 378.53 MiB CPU compute
buffer `[M]` (`bench_server.log`, `sched_reserve:`). Treat compute as a few hundred MiB.

---

## 6. Recommended settings, ranked by expected impact

### 6.1 Speed and memory

| Rank | Setting | Value to try | Why (evidence) | Confidence |
|---:|---|---|---|---|
| 1 | `--threads` | **4** (and `--threads-batch 0`, i.e. same) | llama.cpp's Apple default is the 4 performance cores `[S]`; `--auto` measured 4 beating 8 by 1.4x on this M1 `[M]` | High |
| 2 | `--overlap` | **on**, plus `--trial-overlap` to settle it | Server default is on `[D]`; I/O is ~113 ms/token against 144 ms compute, so there is real I/O to hide `[A]`; not yet measured on this model `[M]` plan says unprobed | Medium |
| 3 | `--cache-mb` | **4096** fixed, or `auto` with `--cache-ceil-mb 6144`; test 6144 on long runs | Dominant lever `[D]`; token cycle 892 MiB, 56 % decode hits at 3.5 GiB resident `[M]`; 4096 vs 5120 was a wash in a 128-token run `[M]` | Medium |
| 4 | `--ctx-size` | **16384** for agents, 8192 for chat, 32768 only if needed - never 1M | KV is ~224 MiB at 32K but ~5.4 GiB at 1M `[A]`; bmoe warns 8192 is too small for a coding agent's first request `[M]` (`bench_server.log:628`) | High |
| 5 | `--ubatch` | **512** when memory matters, **1024** when long prompts dominate | Larger ubatch speeds prompt reading but takes cache memory `[D]`; plan chose 512 at low memory `[M]`; decode is unaffected `[D]` | Medium |
| 6 | `--io-threads` | **4** (try 2) | Plan measured 4 as best for this 1632 KiB slice `[M]`; at that size 2 lanes measured 3132 vs 4 lanes 3011 MiB/s, within noise `[M]`; engine docs say 2 lanes saturate its test device `[D]` | Medium |
| 7 | `--ctx-checkpoints` | **2-4** instead of 8 | Each checkpoint is 54.2 MiB, up to 8 kept ≈ 434 MiB `[M]` (`bench_server.log:632`); they exist so hybrid/recurrent state can restart near an edit `[D]` ([bmoe `docs/settings.md` § Context](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/settings.md)) | Medium |
| 8 | `--dense-weights` | leave `auto`/`anon`; **`pinned`** if it fits | Default is anon; pinned is reclaim-exempt on macOS `[D]`; the earlier runs pinned 4366 MiB successfully `[M]`, today's low-memory plan chose anon `[M]` | Medium |
| 9 | `--threads-batch` | leave 0; optionally test 8 | More threads are documented to help prompt reading `[D]`; untested on this M1 `[X]` | Low |
| 10 | `--prefill-device` | leave CPU; test `MTL0` only if prefill dominates | Plan measured Metal 1.7x faster at wide prefill but refused it on memory (~2075 MiB) `[M]`; prefill here is also I/O-heavy, so the win is uncertain `[X]` | Low |

### 6.2 Keep the defaults

| Setting | Value | Why |
|---|---|---|
| `--cache-half-life` | 8 | Decayed frequency beats LRU below a cycle `[D]` ([cache-sizing](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/cache-sizing.md)) |
| `--cache-discard` | on | On macOS this offers pages as purgeable instead of swapping; measured 0 swap vs ~1 GB/run pinned `[D]` |
| `--cache-brake` | on | Halves an unaffordable cache instead of letting it thrash `[D]` |
| `--cache-pin` | on (leave it) | Where discard is supported, discard is the effective policy `[D]` |
| `--cache-prefill-cold` | on | Halved long-prompt reads on the Mac `[D]` |
| Direct I/O | on | Default; macOS uses `F_NOCACHE` `[D]` |
| `--release-mmap` | off | A Windows lever; this run keeps a mapped embedding table anyway `[M]` |
| `--cache-type-k/-v` | `q8_0` (default) or `f16` | V quantization needs FA `[S]`; at 16K-32K the difference is ~85 MiB, so choose on quality, not speed `[A]` |

### 6.3 Quality / sampling

| Setting | Value | Source |
|---|---|---|
| `--temp` | 1.0 | `[D]` publisher |
| `--top-p` | 1.0 | `[D]` publisher |
| `--top-k` | 0 (off) | `[D]` Unsloth's llama.cpp example |
| min-p | 0.005 | `[D]` publisher - **not exposed by bmoe-cli 0.59.0** `[M]`; send it in the API request if the server accepts it |
| `--reasoning-effort` | `high` (default), `low` for latency, `max` for hard tasks | `[D]` publisher; template default confirmed `[M]` |
| `--think` / `--no-think` | think for coding, no-think for speed | `[D]` bmoe default is off |

### 6.4 Leave off until measured

| Knob | Why |
|---|---|
| `--prefetch` | 2x slowdown measured on gpt-oss; predictor weak `[D]` |
| `--predict-prefetch`, `--route-ahead` | Experimental; route-ahead is lossy `[D]` |
| `--drop-cold-experts`, `--expert-substitute`, `--n-expert-used <10>` | Lossy; change answers, and some are non-reproducible `[D]` ([limitations](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/limitations.md)) |
| `--mtp` | The MTP sidecar is not downloaded; a verify batch also widens the expert read set `[D]` |
| `--ngram` | Same verify-batch caveat; plausible for repetitive code but unmeasured here `[X]` |

---

## 7. A concrete starting command

```bash
MODEL=~/models/gguf/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf

bmoe-server -m "$MODEL" \
  --ctx-size 16384 \
  --ubatch 512 \
  --threads 4 --threads-batch 4 \
  --io-threads 4 \
  --cache-mb 4096 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --ctx-checkpoints 2 \
  --overlap \
  --temp 1.0 --top-p 1.0 --top-k 0 \
  --think --reasoning-effort high
```

- Replace `--cache-mb 4096` with `--cache-mb auto --cache-ceil-mb 6144` if you prefer the planner to size it; the ceiling is the important half `[D]`.
- Use `--ctx-size 8192` for plain chat, `32768` only if the KV/compute spend is acceptable.
- Add `--no-think` for the fastest replies.
- Do **not** add `--prefetch`, `--drop-cold-experts`, or `--n-expert-used` while establishing a baseline.

---

## 8. Uncertainty register

| Claim | Status |
|---|---|
| 10 experts + 1 shared, 6.7 B active | **Documented and confirmed in GGUF metadata** |
| 1M context is supported | **Documented**; practical on 16 GB only at small contexts |
| Sampling temp 1.0 / top-p 1.0 / min-p 0.005 | **Documented**; min-p unavailable in this CLI |
| KV grows linearly with context here | **Derived** from the 8192-token buffers; exact only because no layer is sliding-window |
| `-t 4` is best on this M1 | **Measured** by the planner's own thread trials |
| `--io-threads 4` is best | **Measured**, but 2 lanes is within noise at this slice size |
| `--overlap` helps on this model | **Inferred** from the I/O-vs-compute split; unprobed |
| 6 GiB cache improves hit rate over 4 GiB | **Plausible but unproven**; the 4096→5120 pair showed no gain in 128 tokens |
| `--prefetch` helps here | **Unlikely**; measured a 2x slowdown on another model, never re-measured at top-10 |
| `--ngram` / `--mtp` help here | **Untested**; MTP file absent |
| Metal prefill would speed this up | **Untested**; measured faster at wide prefill but refused on memory, and prefill is I/O-heavy |
| Streamed output is byte-identical for NemoChonk | **Not gated yet** by bmoe's own admission |

---

## 9. Sources

**Model publishers**
- Mistral AI, `mistralai/NemoChonk-Nano-95B-A7B-Preview` model card: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview (Specifications, Usage Guidelines, Usage, Benchmarks, Model Provenance)
- Unsloth, `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` model card: https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF
- Unsloth, "Mistral 5 Nano (NemoChonk 95B) - How to Run Locally": https://unsloth.ai/docs/models/mistral-5-nemochonk (Recommended Settings, Usage Guide, GGUF KLD Benchmarks)
- ggml-org GGUF card: https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF

**bmoe (BigMoeOnEdge) 0.59.0**
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/cache-sizing.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/moe-streaming.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/prefetch.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/pressure.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/settings.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/limitations.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/seam.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/which-models-stream.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/platforms.md
- https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/community-benchmarks.md

**llama.cpp (bundled by bmoe)**
- `common/common.h` L489-L490 (batch defaults): https://github.com/ggml-org/llama.cpp/blob/master/common/common.h
- `common/arg.cpp` L1556-L1576, L1710-L1723, L1843-L1852, L2530-L2554 (threads, batch, flash attention, cache types): https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp
- `common/common.cpp` L108-L121, L206-L250 (Apple thread default = performance cores): https://github.com/ggml-org/llama.cpp/blob/master/common/common.cpp
- `src/llama-context.cpp` L670-L672 (quantized V requires Flash Attention): https://github.com/ggml-org/llama.cpp/blob/master/src/llama-context.cpp
- `docs/moe-cache.md`: https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md
- `docs/build.md` § Metal Build: https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md

**Local artifacts on this machine (read-only)**
- `~/models/gguf/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/bench_server.log` (cache 4096 run)
- `~/models/gguf/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/bench_server_5120.log` (cache 5120 run)
- `~/models/gguf/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/bench_resp_5120.json` (timings)
- `~/Library/Application Support/BigMoeOnEdge/routing/5e318abe081e19e2.knobs` and the other `*.knobs` records
- `bmoe-cli --describe-params` (0.59.0 parameter schema) and `bmoe-cli --auto --plan` output on 2026-12-22

## Local measurements (M1 16 GB, bmoe-server 0.59.0, UD-Q4_K_XL)

All runs: `--auto --overlap`, Q8_0 K/V, 4 compute threads unless noted, greedy, 3,802-token prompt, 128 generated tokens (short runs: 387-token prompt, 32 tokens).

| Config | Ready | Prefill tok/s | Gen tok/s | Decode cache hit | Overall hit | Peak RSS | Compressed/swap |
|---|---|---|---|---|---|---|---|
| 8k ctx, cache 4096 (baseline) | 43 s | 23 | 3.7 | 56% | 32% | 9.5 GiB | 312 MiB |
| 8k ctx, cache 5120 | 22 s | 23 | 3.4 | 56% @ 3532 MiB | 32% | 12.2 GiB | 0 |
| 8k ctx, `-t 8` | 23 s | 21 | 2.9 | 55% | 32% | - | - |
| 8k ctx, `--io-threads 8` | 23 s | 21 | 3.7 | 56% | 32% | - | - |
| 64k ctx (short) | 22 s | 17 | 3.4 | - | 26% | 9.8 GiB | 579 MiB |
| 128k ctx (short) | 25 s | 18 | 3.5 | - | 26% | 9.8 GiB | 928 MiB |
| 128k ctx, ubatch 512 (full) | 22 s | 20 | 3.8 | 56% | 27% | 9.8 GiB | 927 MiB |
| 128k ctx, cache 3072 (short) | 25 s | 18 | 3.6 | - | 25% | 9.8 GiB | 921 MiB |

Takeaways:
- 128k context fits and runs at cache 4096; it costs ~13% prefill throughput (23 -> 20 tok/s) and ~5 points of overall cache hit versus 8k.
- A larger expert cache (5120) gave no gain and raised RSS by ~2.7 GiB; 3072 lowered hits to 25%. 4096 MiB is the sweet spot.
- 8 compute threads are clearly worse (2.9 vs 3.7 tok/s); 8 I/O lanes raised flash read from 3494 to 4086 MiB/s but did not raise end-to-end throughput.
- ~0.9 GiB is compressed by macOS at 128k regardless of cache size (921-928 MiB at 3072, 4096 and 5120 requests), so it comes from the fixed footprint, not the expert cache.

### Speed experiments (128k ctx, 249-token prompt, 128 tokens, greedy)

| Config | Gen tok/s | Decode hit | Experts read | Note |
|---|---|---|---|---|
| baseline | 3.9 | 52% | 53.5 GiB | |
| `--ngram` | - | - | - | **fails**: "failed to roll back the rejected draft tokens from the KV cache" (hybrid SSM state cannot roll back a draft) |
| `--prefetch 2` | 4.0 | 59% | 49.7 GiB | small, consistent gain |

Speculative decoding (ngram or MTP) is not usable with this hybrid model in bmoe 0.59.0. `--prefetch 2` is the only cheap lever that helped.

### IQ3_XXS vs Q4_K_XL (M1 16 GB, 128k ctx, 4096 MiB cache, 4 threads, greedy)

| Metric | Q4_K_XL (2 shards, 53.4 GB) | IQ3_XXS (1 file, 41.4 GB) |
|---|---|---|
| Prefill, 3,802 tok | 20 tok/s | **58 tok/s** |
| Prefill read | 162,413 MiB | 1,925 MiB |
| Generation | 3.8 tok/s | **4.7 tok/s** |
| Cache hit (full run) | 27% | 54% |
| Experts read (full run) | 52,565 MiB | 35,641 MiB |
| Generation, 249-tok prompt | 3.9 tok/s | **4.8 tok/s** |
| Decode cache hit (249-tok) | 52% | 57% |
| Session footprint / RSS | 5,374 / 9,763 MiB | 7,335 / 5,778 MiB |
| Compressed/swap | 927 MiB | 1,695 MiB |

The smaller file is both faster and fits more experts in the fixed 4096 MiB cache, so hit rate roughly doubles. Quality is lower than Q4_K_XL. Disk after download: ~36 GB free.

### IQ3_XXS follow-ups

- `--prefetch 2`: 4.8 tok/s, same 54% hit rate and same experts read as without it - neutral on IQ3.
- Quality spot checks (greedy, reasoning budget 0/512): a `merge_sorted` implementation was correct (dedupes across and within lists, O(n+m) time) and the bat-and-ball puzzle gave the correct $0.05 with clean reasoning. Short-prompt generation ran at 5.35-5.38 tok/s with 60-72% decode cache hits.
- Memory-pressure warning observed in every CLI run: 364-570 experts were dropped by the system, and the cache re-read 74-77 experts/token it had already paid for. This is the main remaining inefficiency; a lighter desktop load would reduce it.
