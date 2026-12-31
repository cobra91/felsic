# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

add_library(felsic_image STATIC
  src/klein9b_scheduler.cpp
  src/klein9b_loader.cpp
  src/klein9b_runner.cpp
  src/lora_loader.cpp
  src/png_writer.cpp
  src/qwen3_loader.cpp
  src/qwen3_runner.cpp
  src/safetensors_reader.cpp
  src/vae_ops.cpp
  src/vae_decoder.cpp
)

target_include_directories(felsic_image PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(felsic_image PUBLIC
  felsic_kernels
)
