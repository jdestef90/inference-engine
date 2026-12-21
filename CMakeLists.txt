cmake_minimum_required(VERSION 3.24)

project(m1infer
  VERSION 0.1.0
  DESCRIPTION "M1 local LLM inference engine"
  LANGUAGES CXX OBJCXX)

# ---------------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release)
endif()

option(M1INFER_ENABLE_SANITIZERS
  "Enable AddressSanitizer + UndefinedBehaviorSanitizer (Debug builds)" OFF)

# ---------------------------------------------------------------------------
# First-party compile flags
#
# Release:            -O3 -mcpu=apple-m1
# Debug/Sanitizer:    -O1 -g -fsanitize=address,undefined
# Strict warnings:    -Wall -Wextra -Wpedantic (first-party targets only;
#                     third_party/ is included as SYSTEM)
# Objective-C++:      .mm + -fobjc-arc only in platform bridges
#                     (metal for Metal, platform for OS facilities; ADR-0008)
# ---------------------------------------------------------------------------
add_library(m1infer_flags INTERFACE)

target_compile_options(m1infer_flags INTERFACE
  -Wall -Wextra -Wpedantic
  $<$<CONFIG:Release>:-O3>
  $<$<CONFIG:Release>:-mcpu=apple-m1>
  $<$<CONFIG:Debug>:-O1>
  $<$<CONFIG:Debug>:-g>)

if(M1INFER_ENABLE_SANITIZERS)
  target_compile_options(m1infer_flags INTERFACE
    -fsanitize=address,undefined -fno-omit-frame-pointer -g)
  target_link_options(m1infer_flags INTERFACE
    -fsanitize=address,undefined)
endif()

# ---------------------------------------------------------------------------
# Vendored dependencies (SYSTEM includes; zero warnings from third-party code)
# ---------------------------------------------------------------------------
add_subdirectory(third_party)

# ---------------------------------------------------------------------------
# Internal static libraries
# ---------------------------------------------------------------------------
add_subdirectory(src/core)
add_subdirectory(src/weights)
add_subdirectory(src/metal)
add_subdirectory(src/platform)
add_subdirectory(src/server)

# ---------------------------------------------------------------------------
# m1infer CLI binary (serve | pack | bench)
# ---------------------------------------------------------------------------
add_subdirectory(src/cli)

# ---------------------------------------------------------------------------
# Tests (doctest + CTest; never linked into m1infer)
# ---------------------------------------------------------------------------
enable_testing()
add_subdirectory(tests)

# ---------------------------------------------------------------------------
# Tier-2 release-gate benchmark suite (#32): zero-dependency stdlib Python 3
# harness gating m1infer against docs/benchmarks/m1-16gb-baseline.json.
# `cmake --build <build> --target bench` runs the full multi-model suite
# (hours on a 16 GB M1: parity oracle loads, ~64K-token ping-pong, 4-model
# swap rotation); use --dry-run / --gates subsets for smoke checks, e.g.
#   python3 scripts/bench_suite.py --m1infer <build>/src/cli/m1infer --dry-run
# The harness exits non-zero if any hard release gate FAILs or is SKIPped
# (missing model/oracle/not-wired bench mode) unless --allow-skip is given.
# Tier split (ADR-0005/ARCH §10, finding #6): the Tier-2 harness and its
# Python unit tests are NOT registered with CTest (Tier-1 stays the fast
# doctest suite). Run the harness-logic tests standalone:
#   python3 scripts/test_bench_suite.py
# ---------------------------------------------------------------------------
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
  add_custom_target(bench
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/bench_suite.py
            --m1infer $<TARGET_FILE:m1infer>
            --baseline ${CMAKE_CURRENT_SOURCE_DIR}/docs/benchmarks/m1-16gb-baseline.json
            ${M1INFER_BENCH_ARGS}
    DEPENDS m1infer
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Tier-2 release-gate bench suite (#32): full run gates parity/performance/pingpong/memory"
    USES_TERMINAL)
else()
  add_custom_target(bench
    COMMAND ${CMAKE_COMMAND} -E echo "Python3 not found: bench suite (#32) unavailable"
    COMMENT "bench target unavailable without Python3")
endif()