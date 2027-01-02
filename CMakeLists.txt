# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

cmake_minimum_required(VERSION 3.24)
project(felsic VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FELSIC_ENABLE_CUDA "Enable NVIDIA CUDA probing and custom kernels" OFF)
option(FELSIC_BUILD_STRATA "Build vendored Strata engine from third_party/strata/engine" OFF)
option(FELSIC_BUILD_TESTS "Build C++ unit tests" ON)

find_package(Threads REQUIRED)

if(FELSIC_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "86;89;120" CACHE STRING "Target CUDA SM architectures" FORCE)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

# 1. Protected Source-Available CUDA/C++ kernels library (LICENSE-KERNELS)
add_subdirectory(kernels)

# 1b. MiniCPM-o 5.5 Omni Engine (AGPL-3.0 + Sec. 7(b), zero MIT code)
add_subdirectory(engines/omni)
add_subdirectory(engines/image)
add_subdirectory(engines/video)

# 2. Optional Strata LLM backend (MIT, third_party/strata/engine)
if(FELSIC_BUILD_STRATA)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/strata/engine/CMakeLists.txt")
    add_subdirectory(third_party/strata/engine)
  else()
    message(FATAL_ERROR
      "FELSIC_BUILD_STRATA=ON but third_party/strata/engine was not found. "
      "Run: git submodule update --init --recursive")
  endif()
endif()

# 2b. Native C++ in-process Strata wrapper (AGPL-3.0 + Sec. 7(b))
add_subdirectory(engines/llm)

# 3. Felsic Core Library (DeviceManager, Scheduler, StrataBridge, EndpointRegistry, MediaEngine, HttpServer)
add_library(felsic_core STATIC
  core/src/device_manager.cpp
  core/src/scheduler.cpp
  core/src/strata_bridge.cpp
  core/src/endpoint_registry.cpp
  core/src/media_engine.cpp
  core/src/http_server.cpp
)

target_include_directories(felsic_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/include
)

target_link_libraries(felsic_core PUBLIC
  felsic_kernels
  felsic_omni
  felsic_image
  felsic_video
  felsic_llm
  Threads::Threads
)

if(WIN32)
  target_link_libraries(felsic_core PUBLIC ws2_32)
else()
  target_link_libraries(felsic_core PUBLIC ${CMAKE_DL_LIBS})
endif()

target_compile_definitions(felsic_core PUBLIC
  FELSIC_VERSION="${PROJECT_VERSION}"
)

if(FELSIC_ENABLE_CUDA)
  target_compile_definitions(felsic_core PUBLIC FELSIC_HAS_CUDA=1)
  target_link_libraries(felsic_core PUBLIC CUDA::cudart)
endif()

# 4. Felsic Unified Daemon CLI (felsicd)
add_executable(felsicd
  core/src/main.cpp
)

target_link_libraries(felsicd PRIVATE felsic_core)

# 5. Unit Tests & CUDA Kernel Parity/Bench
if(FELSIC_BUILD_TESTS)
  enable_testing()
  add_executable(felsic_tests tests/core_tests.cpp)
  target_link_libraries(felsic_tests PRIVATE felsic_core felsic_omni)
  add_test(NAME felsic_core_tests COMMAND felsic_tests)

add_executable(felsic_image_scheduler_test tests/image_scheduler_test.cpp)
target_link_libraries(felsic_image_scheduler_test PRIVATE felsic_image)
add_test(NAME felsic_image_scheduler_tests COMMAND felsic_image_scheduler_test)

add_executable(felsic_h3_loader_test tests/h3_loader_test.cpp)
target_link_libraries(felsic_h3_loader_test PRIVATE felsic_video)
add_test(NAME felsic_h3_loader_tests COMMAND felsic_h3_loader_test)

add_executable(felsic_klein9b_gen tests/klein9b_gen_cli.cpp)
target_link_libraries(felsic_klein9b_gen PRIVATE felsic_image)

add_executable(felsic_h3_gen tests/h3_gen_cli.cpp)
target_link_libraries(felsic_h3_gen PRIVATE felsic_video felsic_image)

add_executable(felsic_h3_video_gen tests/h3_video_gen_cli.cpp)
target_link_libraries(felsic_h3_video_gen PRIVATE felsic_video felsic_image)

  if(FELSIC_ENABLE_CUDA)
    add_executable(felsic_kernels_bench tests/kernels_bench.cpp)
    target_link_libraries(felsic_kernels_bench PRIVATE felsic_kernels CUDA::cudart)
    add_test(NAME felsic_kernels_parity COMMAND felsic_kernels_bench)

    add_executable(felsic_klein9b_bench tests/klein9b_kernels_bench.cpp)
    target_link_libraries(felsic_klein9b_bench PRIVATE felsic_kernels CUDA::cudart)
    add_test(NAME felsic_klein9b_parity COMMAND felsic_klein9b_bench)

    add_executable(felsic_klein9b_block_test tests/klein9b_block_test.cpp)
    target_link_libraries(felsic_klein9b_block_test PRIVATE felsic_kernels CUDA::cudart)
    add_test(NAME felsic_klein9b_block_parity COMMAND felsic_klein9b_block_test)

    add_executable(felsic_klein9b_double_block_test tests/klein9b_double_block_test.cpp)
    target_link_libraries(felsic_klein9b_double_block_test PRIVATE felsic_kernels CUDA::cudart)
    add_test(NAME felsic_klein9b_double_block_parity COMMAND felsic_klein9b_double_block_test)

    add_executable(felsic_omni_attn_test tests/omni_attn_test.cpp)
    target_link_libraries(felsic_omni_attn_test PRIVATE felsic_kernels CUDA::cudart)
    add_test(NAME felsic_omni_attn_parity COMMAND felsic_omni_attn_test)

    add_executable(felsic_vae_cuda_test tests/vae_cuda_test.cpp)
    target_link_libraries(felsic_vae_cuda_test PRIVATE felsic_kernels felsic_image CUDA::cudart)
    add_test(NAME felsic_vae_cuda_parity COMMAND felsic_vae_cuda_test)

    add_executable(felsic_les_ring_test tests/les_ring_test.cpp)
    target_link_libraries(felsic_les_ring_test PRIVATE felsic_kernels CUDA::cudart)
    add_test(NAME felsic_les_ring_parity COMMAND felsic_les_ring_test)

    add_executable(felsic_kquant_bench tests/kquant_bench.cpp)
    target_link_libraries(felsic_kquant_bench PRIVATE felsic_kernels CUDA::cudart)
    add_test(NAME felsic_kquant_parity COMMAND felsic_kquant_bench)

    add_executable(felsic_quant_dispatch_test tests/quant_dispatch_test.cpp)
    target_link_libraries(felsic_quant_dispatch_test PRIVATE felsic_kernels CUDA::cudart)
    add_test(NAME felsic_quant_dispatch_parity COMMAND felsic_quant_dispatch_test)

    add_executable(felsic_h3_ops_test tests/h3_ops_test.cpp)
    target_link_libraries(felsic_h3_ops_test PRIVATE felsic_kernels CUDA::cudart)
    add_test(NAME felsic_h3_ops_parity COMMAND felsic_h3_ops_test)

    add_executable(felsic_ampere_kernels_test tests/ampere_kernels_test.cpp)
    target_link_libraries(felsic_ampere_kernels_test PRIVATE felsic_kernels CUDA::cudart)
    add_test(NAME felsic_ampere_kernels_parity COMMAND felsic_ampere_kernels_test)

    add_executable(felsic_minicpm_kernels_test tests/minicpm_kernels_test.cpp)
    target_link_libraries(felsic_minicpm_kernels_test PRIVATE felsic_kernels CUDA::cudart)
    add_test(NAME felsic_minicpm_kernels_parity COMMAND felsic_minicpm_kernels_test)
  endif()
endif()
