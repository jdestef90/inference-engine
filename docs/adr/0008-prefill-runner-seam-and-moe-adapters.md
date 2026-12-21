---
status: accepted
---

# Keep the Prefill Runner seam for dense layer stages, delete the MoE pass-through adapters

We will keep `PrefillRunner` as the layer-stage interface implemented by the dense `Qwen35PrefillRunner` and `Gemma4PrefillRunner` (the v2 ANE hook), and delete `Qwen35MoePrefillRunner` and `Gemma4MoePrefillRunner`: each MoE runner will call its own layer stage directly, keep only its `LayerView` storage, and drop the parallel `LayerWeightsView` array plus the `prefill_runner()` / `layer_weights_view()` accessors.

The seam earns its place where it is the module: in the dense runners the `*PrefillRunner` owns the kernels, scratch layout and layer math, and the runner's `layers_` storage already *is* `std::vector<LayerWeightsView>`, so the interface names a real boundary without duplicating state. Around the MoE runners it is a hollow adapter. `Qwen35MoeRunner::run_chunk` calls `prefill_runner_->run_layer_stage`, which calls straight back into `owner_.run_layer_stage_impl` (the same for `Gemma4MoeRunner`): a runner → adapter → runner cycle that adds a class and an indirection without owning any behaviour. `run_layer_stage_impl` reads exactly one field from the `LayerWeightsView` argument, `layer_weights.layer_idx`; every other weight comes from `layers_[l]`. The `layer_weights_views_` array exists only to satisfy that argument, and is filled field by field from `layers_` in the constructor, so every new MoE weight has to be mirrored into a second view of the same data or silently diverge. Finally, no production code consumes the polymorphic seam for MoE: `real_engine.cpp` already calls `moe_runner_->max_chunk_tokens()` / `set_max_chunk_tokens()` directly, and the only code that holds a `PrefillRunner&` for an MoE runner is the two runner tests.

## Considered Options

- **Keep the seam as-is (the adapter stays)**: Preserves a single layer-stage signature across all four families and a swap point for a future ANE MoE backend, but the swap point is never exercised outside tests, while the cycle, the extra class per family and the second weight view are paid every day. A polymorphic seam whose only client is a test is a hypothetical seam.
- **Delete the adapter and call the layer stage directly (recommended)**: `run_chunk` calls the runner's layer stage with the layer index, the `LayerWeightsView` argument disappears, and `layer_weights_views_` with it. This breaks the cycle, deletes two views of one thing, and removes two shallow classes. The MoE runners stop satisfying `PrefillRunner`, but nothing in production relied on that; when an interface is genuinely needed (for example a real ANE MoE backend), it can be implemented on the runner itself at that point.
- **Implement the interface on the runner itself**: Removes the adapter class and the cycle, but `PrefillRunner::run_layer_stage` still takes a `LayerWeightsView`, so the runner either keeps the duplicate view to satisfy its own virtual method or the shared interface has to change for every family. It also makes the runner polymorphic for no production caller. A partial win over the status quo, but it keeps the duplication this ADR exists to remove.

## Consequences

- **Dense runners unchanged**: `Qwen35PrefillRunner` and `Gemma4PrefillRunner` remain the concrete `PrefillRunner` implementations, so the v2 ANE hook story in `ARCHITECTURE.md` still holds for dense layer stages. If ANE ever needs to offload MoE layers, the interface is added to the MoE runner then, with an ADR, instead of being guessed in advance.
- **MoE runners own their stage**: `Qwen35MoeRunner` and `Gemma4MoeRunner` expose `max_chunk_tokens()` / `set_max_chunk_tokens()` (already the production API) and call a private layer stage from `run_chunk`; `LayerWeightsView` is no longer part of their surface.
- **Tests follow the module**: the two "exposes PrefillRunner seam" runner tests become scratch/ledger and chunk-bound tests against the runner's own API; no test drives a polymorphic view of an MoE runner.
- **`prefill_runner.hpp` keeps its shared types**: `PrefillRunner`, `LayerWeightsView`, `ActivationChunk`, `ActivePrefixState`, `PrefixCheckpointRef` and `PrefillStageResult` stay for the dense runners, the Warm Prefix Turn lifecycle and `qwen4exp` attention, which consume them directly.
