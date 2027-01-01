# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

add_library(felsic_video STATIC
  src/h3_loader.cpp
  src/h3_vae.cpp
  src/h3_vae_decoder.cpp
  src/h3_postprocess.cpp
  src/h3_qwen3vl_runner.cpp
  src/h3_dit_runner.cpp
  src/h3_audio_vae.cpp
)

target_include_directories(felsic_video PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(felsic_video PUBLIC
  felsic_image
  felsic_kernels
)

if(FELSIC_ENABLE_CUDA)
  target_link_libraries(felsic_video PUBLIC CUDA::cudart)
endif()
