# core — Memory Ledger, Model Coordinator, Paged Radix Tree, Prefix Store,
# tokenizers, sampler, Prefill Runner (ticket #16 lands the Memory Ledger).
add_library(m1infer_core STATIC)
add_library(m1infer::core ALIAS m1infer_core)

target_sources(m1infer_core
  PRIVATE
    memory_ledger.cpp
    gdn_rollback.cpp
    model_coordinator.cpp
    ane_prefill.cpp
    ane_mil_writer.cpp
    ane_bundle.cpp
    prefix_cache.cpp
    prefix_pool.cpp
    prefix_state.cpp
    prefix_store.cpp
    ram_resident_loader.cpp
    qwen35_tokenizer.cpp
    gemma4_tokenizer.cpp
    gemma4_runner.cpp
    gemma4moe_runner.cpp
    lfm2moe_runner.cpp
    gemma4_mtp.cpp
    dflash2_runner.cpp
    dflash2_speculator.cpp
    sampler.cpp
    spec_policy.cpp
    speculative_turn.cpp
    suffix_drafter.cpp
    stage_profiler.cpp
    joined_phase_sampler.cpp
    expert_residency.cpp
    expert_streamed.cpp
    expert_streamed_loader.cpp
    qwen35moe_runner.cpp
    qwen35_ane_executor.hpp
    qwen35_ane_executor.cpp
    qwen35_runner.cpp
    qwen3next_speculate.cpp
    qwen2_draft_runner.cpp
    qwen4exp_runner.cpp
    qwen4exp_prefix.cpp
    qwen4exp_internal.hpp
    qwen4exp_attention.cpp
    qwen4exp_ssm.cpp
    qwen4exp_metal_runner.cpp
    qwen4exp_nextn.cpp
    qwen4exp_ple.cpp
    ple_table_cache.cpp)

target_include_directories(m1infer_core
  PUBLIC include)

target_link_libraries(m1infer_core
  PUBLIC
    m1infer_flags
    m1infer::weights
    m1infer::metal)

# Accelerate for CPU-side reference math and small vector ops (ADR-0005).
target_link_libraries(m1infer_core PUBLIC "-framework Accelerate")