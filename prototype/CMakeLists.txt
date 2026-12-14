cmake_minimum_required(VERSION 3.20)
project(m1_hotpath_prototype LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(m1_hotpath_prototype
    src/main.cpp
    src/mem_telemetry.cpp
    src/gguf_probe.cpp
    src/metal_ctx.mm
    src/prefix_store.cpp
)

target_include_directories(m1_hotpath_prototype PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(m1_hotpath_prototype PRIVATE
    -O3
    -mcpu=apple-m1
    -Wall
    -Wextra
    -Wpedantic
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
)

target_compile_definitions(m1_hotpath_prototype PRIVATE
    PROTOTYPE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(m1_hotpath_prototype PRIVATE
    "-framework Metal"
    "-framework Foundation"
    "-framework Accelerate"
)
