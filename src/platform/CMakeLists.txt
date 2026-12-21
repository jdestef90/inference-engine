# platform — OS-facility bridges in Objective-C++ (ADR-0008): the Darwin
# dispatch memory-pressure source behind the core port. No Metal here.
add_library(m1infer_platform STATIC)
add_library(m1infer::platform ALIAS m1infer_platform)

target_sources(m1infer_platform
  PRIVATE
    memory_pressure.mm)

target_include_directories(m1infer_platform
  PUBLIC include)

# -fobjc-arc strictly on the .mm files in this library.
set_source_files_properties(memory_pressure.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

target_link_libraries(m1infer_platform
  PUBLIC
    m1infer_flags
    m1infer::core
  PRIVATE
    "-framework Foundation")
