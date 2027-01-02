# metal — isolated Obj-C++ bridge (ADR-0005): zero-copy vm_allocate-backed
# MTLBuffers, runtime shader compilation with MTLBinaryArchive caching.
# .mm + -fobjc-arc apply to this bridge and the platform bridge (ADR-0008).
add_library(m1infer_metal STATIC)
add_library(m1infer::metal ALIAS m1infer_metal)

target_sources(m1infer_metal
  PRIVATE
    zero_copy_buffer.mm
    ane_shared_surface.mm
    ane_layer_model.mm
    shader_runtime.mm
    dense_kernels.mm
    moe_kernels.mm
    shared_event_sync.mm
    paged_attention.mm
    gated_delta_net.mm
    ple.mm
    hyper_connection.mm
    bf16_kernels.mm
    dflash2_kernels.mm
    sparse_indexer.mm
    lfm2_kernels.mm
    sha256.cpp)

target_include_directories(m1infer_metal
  PUBLIC include)

# -fobjc-arc strictly on .mm files in this library.
set_source_files_properties(zero_copy_buffer.mm ane_shared_surface.mm ane_layer_model.mm shader_runtime.mm dense_kernels.mm moe_kernels.mm shared_event_sync.mm paged_attention.mm gated_delta_net.mm ple.mm hyper_connection.mm bf16_kernels.mm dflash2_kernels.mm sparse_indexer.mm lfm2_kernels.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

target_link_libraries(m1infer_metal
  PUBLIC m1infer_flags
  PUBLIC "-framework Metal"
  PUBLIC "-framework Foundation"
  PUBLIC "-framework CoreML"
  PUBLIC "-framework CoreVideo"
  PUBLIC "-framework IOSurface")

# Embed the bootstrap smoke shader with a build-time SHA-256 fingerprint
# (pure CMake; no Python or Xcode MetalToolchain — ADR-0005).
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
include(ShaderEmbed)
m1infer_embed_shaders(m1infer_metal M1INFER_METAL_SHADERS_HEADER
  m1infer::metal::shaders
  SHADER_TYPE_HEADER <m1infer/metal/shader_runtime.hpp>
  SHADER_TYPE m1infer::metal::EmbeddedShader
  SOURCES
    "${PROJECT_SOURCE_DIR}/shaders/00_common.metal"
    "${PROJECT_SOURCE_DIR}/shaders/10_gemv.metal"
    "${PROJECT_SOURCE_DIR}/shaders/15_gemv_batch.metal"
    "${PROJECT_SOURCE_DIR}/shaders/16_gemv_rmsnorm.metal"
    "${PROJECT_SOURCE_DIR}/shaders/20_gemm.metal"
    "${PROJECT_SOURCE_DIR}/shaders/30_ops.metal"
    "${PROJECT_SOURCE_DIR}/shaders/40_topk.metal"
    "${PROJECT_SOURCE_DIR}/shaders/45_lfm2_shortconv.metal"
    "${PROJECT_SOURCE_DIR}/shaders/50_moe_gemm.metal"
    "${PROJECT_SOURCE_DIR}/shaders/60_ple.metal"
    "${PROJECT_SOURCE_DIR}/shaders/smoke.metal"
    "${PROJECT_SOURCE_DIR}/shaders/flash_attention.metal"
    "${PROJECT_SOURCE_DIR}/shaders/gated_delta_net.metal"
    "${PROJECT_SOURCE_DIR}/shaders/hyper_connection.metal"
    "${PROJECT_SOURCE_DIR}/shaders/bf16.metal"
    "${PROJECT_SOURCE_DIR}/shaders/dflash2.metal"
    "${PROJECT_SOURCE_DIR}/shaders/sparse_indexer.metal")

target_compile_definitions(m1infer_metal
  PUBLIC M1INFER_EMBEDDED_SHADER_HEADER="${PROJECT_BINARY_DIR}/src/metal/shaders/m1infer_metal_shaders.hpp")