# weights — GGUF parser, .m1pack reader/writer, model metadata & tensor
# descriptors (ticket #17 lands the GGUF loader; this is the bootstrap stub).
add_library(m1infer_weights STATIC)
add_library(m1infer::weights ALIAS m1infer_weights)

target_sources(m1infer_weights
  PRIVATE
    weights.cpp
    gguf.cpp
    xxhash64.cpp
    weight_pack.cpp
    ple_table.cpp)

target_include_directories(m1infer_weights
  PUBLIC include)

target_link_libraries(m1infer_weights
  PUBLIC m1infer_flags)