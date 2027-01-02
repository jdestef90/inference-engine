# CTest binaries (doctest). doctest links into test targets only — never
# into m1infer (ADR-0005).

# Hardware-threshold microbenchmarks (GEMV bandwidth, small-batch latency
# ratio, zero-copy swap growth) are tagged [perf] in the doctest sources.
# The default ctest entry excludes them so a warm or contended machine can
# never turn the suite red for thermal/scheduler reasons; correctness cases
# (kernel math vs CPU reference) always run. Set this ON to additionally
# register a `<name>_perf` entry (label `perf`) that runs only the [perf]
# cases:  cmake -B build -DM1INFER_PERF_TESTS=ON && ctest --test-dir build -L perf
option(M1INFER_PERF_TESTS
  "Register hardware-threshold performance tests (ctest label 'perf')" OFF)

function(m1infer_add_test name)
  cmake_parse_arguments(ARG "PERF" "" "SOURCES;LIBS" ${ARGN})
  add_executable(${name} ${ARG_SOURCES})
  target_link_libraries(${name}
    PRIVATE m1infer_flags m1infer::doctest ${ARG_LIBS})
  if(ARG_PERF)
    # Correctness cases run by default; [perf] cases need an explicit opt-in.
    # doctest filters are full-name wildcards, hence *[perf]* rather than [perf].
    add_test(NAME ${name} COMMAND ${name} --test-case-exclude=*[perf]*)
    if(M1INFER_PERF_TESTS)
      add_test(NAME ${name}_perf COMMAND ${name} --test-case=*[perf]*)
      set_tests_properties(${name}_perf PROPERTIES LABELS perf)
    endif()
  else()
    add_test(NAME ${name} COMMAND ${name})
  endif()
endfunction()

m1infer_add_test(test_memory_ledger
  SOURCES test_memory_ledger.cpp
  LIBS m1infer::core)

# Shared speculative-verify GatedDeltaNet + conv1d + PLE rollback seam (#239).
m1infer_add_test(test_gdn_rollback
  SOURCES test_gdn_rollback.mm
  LIBS m1infer::core)
set_source_files_properties(test_gdn_rollback.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

# ShaderRuntime end-to-end test: .mm so it can drive Metal directly.
# -fobjc-arc matches the metal library's Obj-C++ convention.
m1infer_add_test(test_shader_runtime
  SOURCES test_shader_runtime.mm
  LIBS m1infer::metal)
set_source_files_properties(test_shader_runtime.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

# ZeroCopyBuffer reclamation invariant test: .mm because it wraps MTLBuffer.
# Verifies phys_footprint drops immediately on release; 0.00 MiB swap growth
# is a [perf] case gated behind M1INFER_PERF_TESTS.
m1infer_add_test(test_zero_copy_buffer
  PERF
  SOURCES test_zero_copy_buffer.mm
  LIBS m1infer::metal)
set_source_files_properties(test_zero_copy_buffer.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

# ANE prefill static-shape bucketing (ticket #214): pure host logic.
m1infer_add_test(test_ane_prefill
  SOURCES test_ane_prefill.cpp
  LIBS m1infer::core)

# Native zero-dependency C++ MIL wire-writer + CoreML/ANE load & parity (#235).
m1infer_add_test(test_ane_mil_writer
  SOURCES test_ane_mil_writer.mm
  LIBS m1infer::core "-framework CoreML" "-framework Foundation")
set_source_files_properties(test_ane_mil_writer.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_compile_definitions(test_ane_mil_writer
  PRIVATE M1INFER_ANE_STAGE1A_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures/ane_stage1a_qwen35_l0")

# ANE Prefill Bundle cache key, manifest, cleanup, and serve/bench isolation (#245).
m1infer_add_test(test_ane_bundle
  SOURCES test_ane_bundle.cpp
  LIBS m1infer::core)
target_compile_definitions(test_ane_bundle
  PRIVATE M1INFER_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# Zero-copy IOSurface handoff between Metal and CoreML/ANE (ticket #214).
m1infer_add_test(test_ane_shared_surface
  SOURCES test_ane_shared_surface.mm
  LIBS m1infer::metal "-framework CoreML")
set_source_files_properties(test_ane_shared_surface.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

# Zero-copy AneLayerModel execution over AneSharedSurface (ticket #234).
m1infer_add_test(test_ane_layer_model
  SOURCES test_ane_layer_model.mm
  LIBS m1infer::metal "-framework CoreML")
set_source_files_properties(test_ane_layer_model.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

# Single-layer Qwen3.5-4B ANE vs all-Metal parity test (ticket #234).
m1infer_add_test(test_ane_stage1a_parity
  SOURCES test_ane_stage1a_parity.cpp ${CMAKE_SOURCE_DIR}/src/cli/ane_offline_compile.mm
  LIBS m1infer::core)
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/cli/ane_offline_compile.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_include_directories(test_ane_stage1a_parity PRIVATE ${CMAKE_SOURCE_DIR}/src/cli)
target_compile_definitions(test_ane_stage1a_parity
  PRIVATE M1INFER_ANE_STAGE1A_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures/ane_stage1a_qwen35_l0")

m1infer_add_test(test_dense_kernels
  PERF
  SOURCES test_dense_kernels.cpp
  LIBS m1infer::metal "-framework Accelerate")

m1infer_add_test(test_moe_kernels
  PERF
  SOURCES test_moe_kernels.cpp
  LIBS m1infer::metal "-framework Accelerate")

# Pure harness math for the MoE gather-GEMM isolation microbenchmark (#220):
# no Metal, so it runs anywhere the doctest suite runs.
m1infer_add_test(test_moe_gemm_bench_math
  SOURCES test_moe_gemm_bench_math.cpp)

# Pure phase layout/aggregation of the joined MoE command-buffer decomposition
# (#221): no Metal device needed.
m1infer_add_test(test_joined_phase_sampler
  SOURCES test_joined_phase_sampler.cpp
  LIBS m1infer::core)

m1infer_add_test(test_gguf
  SOURCES test_gguf.cpp
  LIBS m1infer::weights)

m1infer_add_test(test_ram_resident_loader
  SOURCES test_ram_resident_loader.cpp
  LIBS m1infer::core)

m1infer_add_test(test_qwen35_tokenizer
  SOURCES test_qwen35_tokenizer.cpp
  LIBS m1infer::core)

m1infer_add_test(test_gemma4_tokenizer
  SOURCES test_gemma4_tokenizer.cpp
  LIBS m1infer::core)

# qwen4 (gpt2 byte-BPE + tokenizer.ggml.pre=qwen4) shares the qwen35 tokenizer
# implementation; this covers the qwen4-specific pre-tokenizer rules.
m1infer_add_test(test_qwen4_tokenizer
  SOURCES test_qwen4_tokenizer.cpp
  LIBS m1infer::core)

m1infer_add_test(test_sampler
  SOURCES test_sampler.cpp
  LIBS m1infer::core)

# Pure-CPU unified speculative policy core: compiles spec_policy.cpp directly
# with zero Metal, CoreML, Accelerate, or I/O dependencies.
m1infer_add_test(test_spec_policy
  SOURCES test_spec_policy.cpp ${CMAKE_SOURCE_DIR}/src/core/spec_policy.cpp)
target_include_directories(test_spec_policy
  PRIVATE ${CMAKE_SOURCE_DIR}/src/core/include)

# Pure-CPU unified speculative turn module (#411, #407): zero Metal, CoreML,
# Accelerate, or server dependencies.
m1infer_add_test(test_speculative_turn
  SOURCES
    test_speculative_turn.cpp
    ${CMAKE_SOURCE_DIR}/src/core/spec_policy.cpp
    ${CMAKE_SOURCE_DIR}/src/core/speculative_turn.cpp)
target_include_directories(test_speculative_turn
  PRIVATE ${CMAKE_SOURCE_DIR}/src/core/include)

# Zero-RAM suffix/n-gram lookup drafter (#304).
m1infer_add_test(test_suffix_drafter
  SOURCES test_suffix_drafter.cpp
  LIBS m1infer::core)

# DFlash 2 draft runner (#323): fc + norm, SWA KV ring wrap-around, dynamic
# causal conv, low-rank pairwise selector, and synthetic end-to-end draft_block.
m1infer_add_test(test_dflash2_runner
  SOURCES test_dflash2_runner.cpp
  LIBS m1infer::core)

# Bench driver (#151): the shared sampling/decode loop with a fake family,
# so the bench path is testable without loading a model.
m1infer_add_test(test_bench_driver
  SOURCES test_bench_driver.cpp
  LIBS m1infer::core)
target_include_directories(test_bench_driver PRIVATE ${CMAKE_SOURCE_DIR}/src/cli)

m1infer_add_test(test_qwen35_runner
  SOURCES test_qwen35_runner.cpp
  LIBS m1infer::core)
target_include_directories(test_qwen35_runner PRIVATE ${CMAKE_SOURCE_DIR}/src/core)

m1infer_add_test(test_qwen4exp_runner
  SOURCES test_qwen4exp_runner.cpp
  LIBS m1infer::core)

# qwen4exp Prefix State lifecycle: KV Pages, SSM/PLE Prefix Checkpoints,
# branched Warm Prefix Turns, Prefix Store spill/restore, abort boundary.
m1infer_add_test(test_qwen4exp_prefix
  SOURCES test_qwen4exp_prefix.cpp
  LIBS m1infer::core)

# qwen4exp server dispatch: family traits selection, ForwardState generation,
# and reasoning-budget close-tag injection through the unified engine.
m1infer_add_test(test_qwen4exp_server
  SOURCES test_qwen4exp_server.cpp
  LIBS m1infer::server m1infer::httplib m1infer::nlohmann_json)

# qwen4exp full-attention layer parity against a CPU reference: .mm because it
# drives Metal directly (PagedAttention + DenseKernels).
m1infer_add_test(test_qwen4exp_attention
  SOURCES test_qwen4exp_attention.mm
  LIBS m1infer::core)
set_source_files_properties(test_qwen4exp_attention.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

# qwen4exp Metal SSM layer: Hyper-Connections around GatedDeltaNet and around
# the routed MoE + shared expert, checked against the CPU tracer oracle on a
# synthetic model with per-layer expert quant layouts.
m1infer_add_test(test_qwen4exp_ssm
  SOURCES test_qwen4exp_ssm.cpp
  LIBS m1infer::core)

# qwen4exp Sparse Attention Indexer: compressed-block scoring, exact top-k,
# dense fallback and sparse-vs-dense attention parity. Synthetic only.
# qwen4exp Metal trunk + LM head parity against the CPU tracer on a synthetic
# model (Cold Prefill and a second call over populated state).
m1infer_add_test(test_qwen4exp_metal_runner
  SOURCES test_qwen4exp_metal_runner.cpp
  LIBS m1infer::core)

m1infer_add_test(test_qwen4exp_sparse_indexer
  SOURCES test_qwen4exp_sparse_indexer.mm
  LIBS m1infer::core)
set_source_files_properties(test_qwen4exp_sparse_indexer.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

m1infer_add_test(test_gemma4_runner
  SOURCES test_gemma4_runner.cpp
  LIBS m1infer::core)

m1infer_add_test(test_gemma4_mtp
  SOURCES test_gemma4_mtp.cpp
  LIBS m1infer::server)

# On-demand live Qwen3.5-4B verification binary (not registered with ctest).
add_executable(verify_live_qwen35 verify_live_qwen35.cpp)
target_link_libraries(verify_live_qwen35 PRIVATE m1infer_flags m1infer::core)

# On-demand live Qwen4-35B-A3B split-GGUF binding / SSM-layer verification
# binary (not registered with ctest: it needs the real model on disk).
add_executable(verify_live_qwen4exp verify_live_qwen4exp.cpp)
target_link_libraries(verify_live_qwen4exp PRIVATE m1infer_flags m1infer::core)

# On-demand live Gemma-4-12b MTP verification binary (not registered with ctest).
add_executable(verify_live_gemma4_mtp verify_live_gemma4_mtp.cpp)
target_link_libraries(verify_live_gemma4_mtp PRIVATE m1infer_flags m1infer::core)

# On-demand live qwen4 tokenizer verification against llama.cpp on the real
# Qwen4 GGUF (not registered with ctest: it needs the real model on disk).
add_executable(verify_live_qwen4_tokenizer verify_live_qwen4_tokenizer.cpp)
target_link_libraries(verify_live_qwen4_tokenizer PRIVATE m1infer_flags m1infer::core)

# Live Qwen3-Next tokenizer verification against llama.cpp on the real
# On-demand live qwen4exp PLE-table verification binary (not registered with ctest).
add_executable(verify_live_qwen4exp_ple verify_live_qwen4exp_ple.cpp)
target_link_libraries(verify_live_qwen4exp_ple PRIVATE m1infer_flags m1infer::core)

# On-demand live qwen4exp NVMe PLE stream / bounded-cache / swap verification
# binary (not registered with ctest: it needs the real 11 GiB table on disk).
add_executable(verify_live_qwen4exp_ple_cache verify_live_qwen4exp_ple_cache.cpp)
target_link_libraries(verify_live_qwen4exp_ple_cache PRIVATE m1infer_flags m1infer::core)

add_executable(verify_live_qwen4exp_forward verify_live_qwen4exp_forward.cpp)
target_link_libraries(verify_live_qwen4exp_forward PRIVATE m1infer_flags m1infer::core)

# On-demand live qwen4exp expert-streaming / zero-swap verification through the
# Expert-Streamed Metal runner (not registered with ctest: needs the real model).
add_executable(verify_live_qwen4exp_expert_streaming
  verify_live_qwen4exp_expert_streaming.cpp)
target_link_libraries(verify_live_qwen4exp_expert_streaming
  PRIVATE m1infer_flags m1infer::core)

# On-demand live Metal SSM-layer parity against the real two-shard Qwen4 GGUF
# (not registered with ctest: it needs the model on disk and a Metal device).
add_executable(verify_live_qwen4exp_metal_ssm verify_live_qwen4exp_metal_ssm.cpp)
target_link_libraries(verify_live_qwen4exp_metal_ssm PRIVATE m1infer_flags m1infer::core)

# On-demand live zero-swap rotation / synchronous-unload verification through
# the real serve engine (not registered with ctest: it needs the model files).
add_executable(verify_live_qwen4exp_rotation verify_live_qwen4exp_rotation.cpp)
target_link_libraries(verify_live_qwen4exp_rotation PRIVATE m1infer_flags m1infer::server)

m1infer_add_test(test_qwen4exp_nextn
  SOURCES test_qwen4exp_nextn.cpp
  LIBS m1infer::core)

# On-demand live qwen4exp nextn MTP budget-gate harness (#240; not registered with ctest).
add_executable(verify_live_qwen4exp_nextn_budget verify_live_qwen4exp_nextn_budget.cpp)
target_link_libraries(verify_live_qwen4exp_nextn_budget PRIVATE m1infer_flags m1infer::core)

m1infer_add_test(test_paged_attention
  SOURCES test_paged_attention.mm
  LIBS m1infer::metal)
set_source_files_properties(test_paged_attention.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

m1infer_add_test(test_gated_delta_net
  SOURCES test_gated_delta_net.mm
  LIBS m1infer::metal)
set_source_files_properties(test_gated_delta_net.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

m1infer_add_test(test_lfm2_shortconv
  SOURCES test_lfm2_shortconv.mm
  LIBS m1infer::metal)
set_source_files_properties(test_lfm2_shortconv.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

m1infer_add_test(test_lfm2moe_runner
  SOURCES test_lfm2moe_runner.cpp
  LIBS m1infer::core)

add_executable(bench_gdn_prefill bench_gdn_prefill.mm)
target_link_libraries(bench_gdn_prefill PRIVATE m1infer::metal)
set_source_files_properties(bench_gdn_prefill.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

m1infer_add_test(test_ple
  SOURCES test_ple.mm
  LIBS m1infer::metal)
set_source_files_properties(test_ple.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

m1infer_add_test(test_hyper_connection
  PERF
  SOURCES test_hyper_connection.mm
  LIBS m1infer::metal)
set_source_files_properties(test_hyper_connection.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

m1infer_add_test(test_bf16_kernels
  SOURCES test_bf16_kernels.mm
  LIBS m1infer::metal)
set_source_files_properties(test_bf16_kernels.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

m1infer_add_test(test_weight_pack
  SOURCES test_weight_pack.cpp
  LIBS m1infer::weights)

m1infer_add_test(test_prefix_state
  SOURCES test_prefix_state.cpp
  LIBS m1infer::core)

m1infer_add_test(test_prefix_store
  SOURCES test_prefix_store.cpp
  LIBS m1infer::core)

m1infer_add_test(test_server
  SOURCES test_server.cpp
  LIBS m1infer::server m1infer::httplib m1infer::nlohmann_json)

m1infer_add_test(test_gemma4_parser
  SOURCES test_gemma4_parser.cpp
  LIBS m1infer::server)

m1infer_add_test(test_gemma4_attention
  SOURCES test_gemma4_attention.mm
  LIBS m1infer::metal)
set_source_files_properties(test_gemma4_attention.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

m1infer_add_test(test_model_coordinator
  SOURCES test_model_coordinator.cpp
  LIBS m1infer::core m1infer::server)

# Memory-pressure port and Darwin adapter: the one bitmask->level mapping and
# the dispatch source lifecycle.
m1infer_add_test(test_memory_pressure
  SOURCES test_memory_pressure.cpp
  LIBS m1infer::platform)

m1infer_add_test(test_expert_streamed
  SOURCES test_expert_streamed.cpp
  LIBS m1infer::core)

# Pure-CPU unified MoE runner telemetry & Memory Ledger snapshot (#415, #408):
# zero Metal, server, or CLI link dependencies.
m1infer_add_test(test_moe_runner_snapshot
  SOURCES test_moe_runner_snapshot.cpp)
target_include_directories(test_moe_runner_snapshot
  PRIVATE
    ${CMAKE_SOURCE_DIR}/src/core/include
    ${CMAKE_SOURCE_DIR}/src/weights/include)

# Decode-only MoE active-expert (top-k / top-p) pruning (ticket #311).
m1infer_add_test(test_moe_topk_pruning
  SOURCES test_moe_topk_pruning.cpp
  LIBS m1infer::core)

# Bounded NVMe PLE table cache (scan-resistant eviction + Memory Ledger).
m1infer_add_test(test_ple_cache
  SOURCES test_ple_cache.cpp
  LIBS m1infer::core)

m1infer_add_test(test_qwen35moe_runner
  SOURCES test_qwen35moe_runner.cpp
  LIBS m1infer::core)

m1infer_add_test(test_qwen3next_speculate
  SOURCES test_qwen3next_speculate.cpp
  LIBS m1infer::core)

m1infer_add_test(test_qwen2_draft_runner
  SOURCES test_qwen2_draft_runner.cpp
  LIBS m1infer::core)

# DFlash 2 coexistence speculator & companion MemoryLedger carve-out (#324).
m1infer_add_test(test_dflash2_speculator
  SOURCES test_dflash2_speculator.cpp
  LIBS m1infer::core)

m1infer_add_test(test_gemma4moe_runner
  SOURCES test_gemma4moe_runner.cpp
  LIBS m1infer::core m1infer::server)

m1infer_add_test(test_reasoning_budget
  SOURCES test_reasoning_budget.cpp
  LIBS m1infer::server)

m1infer_add_test(test_shared_event_sync
  SOURCES test_shared_event_sync.mm
  LIBS m1infer::metal)
set_source_files_properties(test_shared_event_sync.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

# Dispatch-latency microbench (#121): empty-kernel latency across kernels per
# command buffer, encoders per command buffer and threadgroup count, plus the
# waits/encoders-per-token counter unit test. Links core for the StageProfiler.
m1infer_add_test(test_dispatch_latency
  PERF
  SOURCES test_dispatch_latency.mm
  LIBS m1infer::core)
set_source_files_properties(test_dispatch_latency.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
