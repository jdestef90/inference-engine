# core — Memory Ledger, Model Coordinator, Paged Radix Tree, Prefix Store,
# tokenizers, sampler, Prefill Runner (ticket #16 lands the Memory Ledger).
add_library(m1infer_core STATIC)
add_library(m1infer::core ALIAS m1infer_core)

target_sources(m1infer_core
  PRIVATE
    memory_ledger.cpp)

target_include_directories(m1infer_core
  PUBLIC include)

target_link_libraries(m1infer_core
  PUBLIC m1infer_flags
  PRIVATE m1infer::nlohmann_json)

# Accelerate for CPU-side reference math and small vector ops (ADR-0005).
target_link_libraries(m1infer_core PUBLIC "-framework Accelerate")