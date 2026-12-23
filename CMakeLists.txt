cmake_minimum_required(VERSION 3.20)
project(mini_infer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(MINI_INFER_WERROR "Treat compiler warnings as errors" OFF)

find_package(OpenMP REQUIRED)

add_library(mini_infer_core STATIC
    src/core/memory.cpp
    src/core/mmap_file.cpp
    src/core/thread_pool.cpp
    src/ops/naive_kernels.cpp
    src/ops/avx2_kernels.cpp
    src/ops/quant_kernels.cpp
    src/kv_cache/paged_kv_cache.cpp
    src/model/llama_model.cpp
    src/engine/sampler.cpp
    src/engine/tokenizer.cpp
    src/engine/scheduler.cpp
)

target_include_directories(mini_infer_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(MSVC)
    target_compile_options(mini_infer_core PUBLIC /W4 /arch:AVX2 /O2 $<$<BOOL:${MINI_INFER_WERROR}>:/WX>)
else()
    target_compile_options(mini_infer_core PUBLIC
        -Wall -Wextra -Wpedantic
        $<$<BOOL:${MINI_INFER_WERROR}>:-Werror>
        $<$<BOOL:${MINGW}>:-Wa,-muse-unaligned-vector-move>
        $<$<CONFIG:Release>:-O3 -mavx2 -mfma -mf16c>
        $<$<CONFIG:RelWithDebInfo>:-O2 -mavx2 -mfma -mf16c>
        $<$<CONFIG:Debug>:-O0 -g -mavx2 -mfma -mf16c>
    )
endif()

target_link_libraries(mini_infer_core PUBLIC OpenMP::OpenMP_CXX)

add_executable(mini_infer_cli src/cli/main.cpp)
target_link_libraries(mini_infer_cli PRIVATE mini_infer_core)

add_executable(mini_infer_tests tests/test_all.cpp)
target_link_libraries(mini_infer_tests PRIVATE mini_infer_core)

add_executable(mini_infer_bench benchmarks/bench_engine.cpp)
target_link_libraries(mini_infer_bench PRIVATE mini_infer_core)

add_executable(mini_infer_phase6 benchmarks/bench_phase6.cpp)
target_link_libraries(mini_infer_phase6 PRIVATE mini_infer_core)

add_executable(mini_infer_phase10 benchmarks/bench_phase10.cpp)
target_link_libraries(mini_infer_phase10 PRIVATE mini_infer_core)

add_executable(mini_infer_phase11 benchmarks/bench_phase11.cpp)
target_link_libraries(mini_infer_phase11 PRIVATE mini_infer_core)
