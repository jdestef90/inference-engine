# Architecture review: `inference-engine`

_20 December 2026 · deepening opportunities · 10 candidates_

Vocabulary follows [GLOSSARY.md](../GLOSSARY.md) for the domain and the deep-module design language for architecture: **module**, **interface**, **implementation**, **depth**, **seam**, **adapter**, **leverage**, **locality**.

---

## 1. Collapse the five family runners

**Strength:** Strong · **Dependency:** in-process

**Files:** `src/core/qwen35_runner.cpp`, `gemma4_runner.cpp`, `qwen35moe_runner.cpp`, `gemma4moe_runner.cpp`, `qwen4exp_runner.cpp`

**Before**

```mermaid
flowchart LR
  Q1[qwen35] --> D[duplicated lifecycle]
  Q2[gemma4] --> D
  Q3[qwen35moe] --> D
  Q4[gemma4moe] --> D
  Q5[qwen4exp] --> D
```

**After**

```mermaid
flowchart LR
  F[five families] --> R[Runner module]
  R --> P[family policy: layer math]
  style R fill:#0f172a,color:#fff,stroke:#0f172a
```

**Problem:** each runner restates the same prefill, decode, Warm Prefix Turn and Prefix Pool lifecycle; only the layer math differs. Even file-local helpers are copied verbatim (`align256`, `require_tensor`, `encode_linear`, `make_shader_options`), and `pread_exact` is defined six times.

**Solution:** one runner module whose interface is the lifecycle, with a bounded family policy for layer math hidden behind it.

**Wins**
- Delete four shallow modules
- Locality: Warm Prefix Turn bugs fixed once
- Tests cross one interface
- Leverage: one lifecycle, five families

---

## 2. One generation loop at the server seam

**Strength:** Strong · **Dependency:** ports & adapters

**Files:** `src/server/real_engine.cpp`, `src/server/include/m1infer/server/generation_engine.hpp`

**Before**

```mermaid
flowchart TB
  U[UnifiedEngine] --> F[FamilyEngine]
  U --> Q[Qwen4ExpEngine]
  F --> L1[generate loop]
  Q --> L2[generate loop]
  L1 -. duplicated .-> L2
  classDef leak stroke:#dc2626,stroke-width:2px
  class L1,L2 leak
```

**After**

```mermaid
flowchart TB
  C[HTTP request] --> G[Generate module]
  G --> S{family strategy}
  S --> A[qwen35]
  S --> B[gemma4]
  S --> D[qwen4exp KV policy]
  style G fill:#0f172a,color:#fff,stroke:#0f172a
```

**Problem:** `FamilyEngine::generate` and `Qwen4ExpEngine::generate` are two copies of one loop that have already diverged (pinned KV Pages vs contiguous KV copy-back), and `UnifiedEngine` is a three-way forwarding facade.

**Solution:** one generation module over a family strategy; qwen4exp supplies KV materialisation as a policy; dispatch folds into the strategy choice and the slicing `load_model` overload disappears.

**Wins**
- Delete the forwarding facade
- One loop to test
- Divergence becomes explicit policy
- Interface stops slicing types

---

## 3. One Prefix Pool behind one interface

**Strength:** Strong · **Dependency:** in-process

**Files:** `src/core/qwen35_runner.cpp`, `gemma4_runner.cpp`, `qwen4exp_prefix.cpp`, `prefix_pool_utils.hpp`

**Before**

```mermaid
flowchart LR
  A[Qwen35 PrefixPool] --> X[release · flush · restore · grow]
  B[Gemma4 PrefixPool] --> X
  C[Qwen4Exp PrefixPool] --> X
  X --> G[KvPoolGrowState: 8 fields passed back in]
  classDef leak stroke:#dc2626,stroke-width:2px
  class G leak
```

**After**

```mermaid
flowchart LR
  P[Prefix Pool] --> C[Prefix Cache: pages · COW · spill]
  P --> S[checkpoint policy: SSM · SWA · PLE]
  style P fill:#0f172a,color:#fff,stroke:#0f172a
```

**Problem:** three Prefix Pool classes restate release, flush and restore; `grow` hands the pool's own private fields back to a helper as an eight-field bag, and qwen4exp exposes the same concept through different types with no shared interface.

**Solution:** one Prefix Pool module over the Prefix Cache, with a bounded per-family checkpoint policy; delete `KvPoolGrowState`.

**Wins**
- Locality: paging bugs in one module
- Delete the state bag
- One adapter for the Prefix Store
- Tests hit the pool interface

---

## 4. Delete the Prefill Runner pass-through adapters

**Strength:** Worth exploring · **Dependency:** in-process

**Files:** `src/core/prefill_runner.hpp`, `qwen35moe_runner.cpp`, `gemma4moe_runner.cpp`

**Before**

```mermaid
flowchart LR
  R[MoE Runner] --> A[PrefillRunner adapter]
  A --> R
  R --> V1[LayerView]
  R --> V2[LayerWeightsView]
  classDef leak stroke:#dc2626,stroke-width:2px
  class A leak
```

**After**

```mermaid
flowchart LR
  R[MoE Runner] --> S[run_layer_stage]
  R --> V[one layer view]
  T[tests] -.-> R
  style R fill:#0f172a,color:#fff,stroke:#0f172a
```

**Problem:** the MoE adapter forwards to its owner, which calls back through the adapter, forming a runner → adapter → runner cycle; the polymorphic seam is consumed only by tests, and the runner keeps two views of the same weights to feed it.

**Solution:** call the layer stage directly and keep one layer view; when an interface is genuinely needed, implement it on the runner itself.

**Wins**
- Break the call cycle
- Delete two views of one thing
- Interface implemented where used
- One adapter, not a hypothetical seam

---

## 5. Extract one bench driver from the CLI

**Strength:** Worth exploring · **Dependency:** in-process

**Files:** `src/cli/main.cpp`, `src/core/include/m1infer/core/sampler.hpp`

**Before / After**

| Before: `run_bench`, 1,750 lines | After |
| --- | --- |
| Five architecture branches (qwen4exp, qwen35moe, gemma4moe, gemma4, qwen35), each repeating load → tokenizer → prompt → stop tokens → prefill → decode → print | One **Bench driver** module: load · prompt · prefill · decode · print |
| Nine hand-copied top-k → `Sampler::sample` blocks | One sampling path, next to the Sampler |
| No unit test; exercised only through the Python bench suite | Testable interface; family differences are policy |

**Problem:** `run_bench` is a 1,750-line family dispatch with nine hand-copied sampling blocks, and the Sampler only accepts `TopKCandidate`, so every caller re-implements the conversion.

**Solution:** one bench driver module parameterised by family; move top-k conversion next to the Sampler.

**Wins**
- Leverage: one sampling path
- Bench gains a testable interface
- Five branches shrink to policy
- Locality: timing and printing once

---

## 6. Give HTTP request handling a real module

**Strength:** Worth exploring · **Dependency:** in-process

**Files:** `src/server/server.cpp`, `src/server/include/m1infer/server/server.hpp`

**Before / After**

```mermaid
flowchart TB
  subgraph before["Before: start(), 538 lines"]
    H[HandlerFns: heap bag so lambdas outlive the frame]
    H --> L1[send_error · authorized · require_auth · resolve_entry · run_generation · prepare · handle_generation]
    L1 --> M[handle_generation: non-stream + stream + queue + lease + SSE + 3 error branches]
  end
  subgraph after["After"]
    S[HttpServer members] --> A[auth · resolve_entry · routes]
    S --> G[Generation request: queue · lease]
    S --> T[Stream provider: SSE · errors]
  end
  style S fill:#0f172a,color:#fff,stroke:#0f172a
```

**Problem:** `start()` stuffs seven lambdas into `HandlerFns` only so they outlive its stack frame, and `handle_generation` mixes streaming, queueing, the coordinator lease, SSE and error handling in one body.

**Solution:** make the handlers members of `HttpServer` and split generation handling into a request module behind a small interface.

**Wins**
- Delete a lifetime workaround
- Locality: stream and queue separate
- Interface: one request in, chunks out
- `start()` stops being the module

---

## 7. Collapse the two weight readers and loaders

**Strength:** Worth exploring · **Dependency:** ports & adapters

**Files:** `src/weights/gguf.hpp`, `weight_pack.hpp`, `ram_resident_loader.hpp`, `expert_streamed_loader.hpp`, `src/server/real_engine.cpp`

**Before**

```mermaid
flowchart TB
  S[real_engine] --> A{architecture?}
  A --> G[GgufFile]
  A --> W[WeightPack]
  G --> R[RamResidentPool]
  W --> E[ExpertStreamedPool]
  W -. falls back to .-> G
  classDef leak stroke:#dc2626,stroke-width:2px
  class W,G leak
```

**After**

```mermaid
flowchart TB
  S[real_engine] --> O[WeightSource]
  O --> R[RamResident adapter]
  O --> E[ExpertStreamed adapter]
  O --> M[opened once per turn]
  style O fill:#0f172a,color:#fff,stroke:#0f172a
```

**Problem:** `TensorDescriptor` and `DenseTensorDescriptor` are one concept, `WeightPack` already falls back to `GgufFile`, and the two loaders take different source types, so the server branches on architecture and reopens the same model file several times per turn.

**Solution:** one weight source interface with the two memory strategies as adapters behind it, opened once per turn.

**Wins**
- One file open per turn
- Delete the architecture branch
- Two adapters justify the seam
- One tensor descriptor

---

## 8. Consolidate qwen4exp PLE geometry, drop the dead Metal layer

**Strength:** Worth exploring · **Dependency:** in-process

**Files:** `src/core/qwen4exp_runner.cpp`, `qwen4exp_ple.cpp`, `qwen4exp_attention.cpp`, `src/server/real_engine.cpp`

**Before**

```mermaid
flowchart TB
  B[Qwen4ExpWeights::bind] --> G[open pack · search names · derive rows]
  P[ple_table_rows] --> G
  C[open_ple_cache] --> G
  A[qwen4exp_attention: Metal attention + PLE] -. no production caller .-> G
  classDef leak stroke:#dc2626,stroke-width:2px
  class G leak
```

**After**

```mermaid
flowchart TB
  W[PLE layout · weights module] --> R[Qwen4ExpRunner]
  W --> K[PleTableCache]
  style W fill:#0f172a,color:#fff,stroke:#0f172a
```

**Problem:** the PLE table geometry is recomputed independently by opening the pack and searching tensor names in three modules, while a second Metal attention/PLE implementation has no production callers.

**Solution:** one PLE layout fact owned by the weights module, consumed by the runner and the PLE stream cache; delete the unused Metal layer.

**Wins**
- One fact, one owner
- Delete a dead adapter
- Cache and bind agree by construction
- Locality: PLE geometry in the weights seam

---

## 9. Move the memory-pressure listener out of metal

**Strength:** Speculative · **Dependency:** ports & adapters

**Files:** `src/metal/memory_pressure.mm`, `src/metal/include/m1infer/metal/memory_pressure.hpp`, `src/core/model_coordinator.cpp`, `src/server/server.cpp`

**Before**

```mermaid
flowchart LR
  C[core: ModelCoordinator] --> M[metal: memory_pressure]
  M --> S[server forwarding methods]
  M -. not Metal .-> X[DISPATCH source]
  classDef leak stroke:#dc2626,stroke-width:2px
  class M,X leak
```

**After**

```mermaid
flowchart LR
  C[core: coordinator] --> P[pressure interface]
  P --> D[platform adapter .mm]
  P --> T[test fake]
  style P fill:#0f172a,color:#fff,stroke:#0f172a
```

**Problem:** core depends on metal for a `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` facility that has nothing to do with Metal, the `int` → `MemoryPressureLevel` mapping is repeated, and the server re-exposes forwarding methods.

**Solution:** a platform module behind a small pressure interface, or a core-owned Objective-C++ exception for this one facility, so metal stops being a grab bag for `.mm` files.

**Wins**
- Layering stops lying
- One enum mapping
- Two adapters: Darwin and a fake
- Metal interface matches Metal

> **ADR conflict:** contradicts [ADR-0005](adr/0005-cmake-build-shader-packaging-and-vendored-deps.md), which confines `.mm` files to the metal library, but worth reopening: the module name no longer describes its contents.

---

## 10. Share one stream-parser implementation

**Strength:** Speculative · **Dependency:** in-process

**Files:** `src/server/stream_parser.cpp`, `src/server/include/m1infer/server/stream_parser.hpp`

**Before / After**

| Before: two parsers, shared private half | After |
| --- | --- |
| `Qwen35StreamParser` and `Gemma4StreamParser` both hold `pending_`, `reasoning_text_`, `content_text_`, `tool_calls_`, `reasoning_tokens_`, `reasoning_closed_`, `budget_exhausted_`, `next_tool_index_`, `tool_sequence_`, `drop_leading_continuations_`, plus duplicate `incomplete_utf8_tail_len` / `emit_*` / `clean_close_reasoning` | One **Stream parser** module with the shared state machine inside |
| Only tag recognition and tool-call grammar differ | Grammar is a bounded family policy behind the interface |

**Problem:** two stream parsers duplicate half their private state and helpers behind the same public interface; only tag recognition and tool-call grammar differ.

**Solution:** one parser module with a family grammar policy behind it.

**Wins**
- Delete a duplicated state machine
- Tests hit one interface
- Budget and reasoning logic in one place
- Grammar stays a bounded policy

---

## Top recommendation

**Collapse the five family runners** ([candidate 1](#1-collapse-the-five-family-runners)).

It is the largest duplicated lifecycle, the duplication is plumbing rather than model semantics, and the family-specific part is already separated into Prefill Runner implementations and config structs. Deepening here pays back in locality for every Warm Prefix Turn bug and shrinks the surface the server candidates then have to special-case.
