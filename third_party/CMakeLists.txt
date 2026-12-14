# Vendored third-party dependencies (see VENDORED.md).
#
# Every target here is an INTERFACE library whose include directory is added
# with SYSTEM semantics so -Wall -Wextra -Wpedantic never fires on vendored
# code. doctest is test-only and must never be linked into m1infer.
#
# Each dependency gets a plain real target plus a namespaced m1infer:: ALIAS
# (CMake reserves "::" in target names for ALIAS targets only).

# cpp-httplib (MIT) — HTTP/1.1 + SSE
add_library(m1infer_httplib INTERFACE)
add_library(m1infer::httplib ALIAS m1infer_httplib)
target_include_directories(m1infer_httplib SYSTEM INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/cpp-httplib/include)

# nlohmann/json (MIT) — JSON, wrapped behind thin translation units downstream
add_library(m1infer_nlohmann_json INTERFACE)
add_library(m1infer::nlohmann_json ALIAS m1infer_nlohmann_json)
target_include_directories(m1infer_nlohmann_json SYSTEM INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/nlohmann-json/include)

# google/minja (MIT) — Jinja2 chat-template subset, wrapped behind a thin
# translation unit downstream; depends on nlohmann/json.
add_library(m1infer_minja INTERFACE)
add_library(m1infer::minja ALIAS m1infer_minja)
target_include_directories(m1infer_minja SYSTEM INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/minja/include)
target_link_libraries(m1infer_minja INTERFACE m1infer::nlohmann_json)

# doctest (MIT/UTC) — test-only
add_library(m1infer_doctest INTERFACE)
add_library(m1infer::doctest ALIAS m1infer_doctest)
target_include_directories(m1infer_doctest SYSTEM INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/doctest/include)