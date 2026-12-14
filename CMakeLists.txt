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
# Objective-C++:      .mm + -fobjc-arc strictly inside the metal library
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