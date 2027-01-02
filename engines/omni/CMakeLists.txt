# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

add_library(felsic_omni STATIC
  src/gguf_reader.cpp
  src/agnes31_loader.cpp
  src/qwen4_tokenizer.cpp
  src/agnes31_runner.cpp
  src/dflash2_runner.cpp
  src/mmproj_vision.cpp
  src/minicpm_loader.cpp
  src/minicpm_tokenizer.cpp
  src/minicpm_runner.cpp
)

target_include_directories(felsic_omni PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(felsic_omni PUBLIC
  felsic_kernels
)

add_executable(felsic_omni_inspect
  src/inspect_main.cpp
)

target_link_libraries(felsic_omni_inspect PRIVATE
  felsic_omni
)

add_executable(felsic_agnes_chat
  src/agnes_chat_main.cpp
)

target_link_libraries(felsic_agnes_chat PRIVATE
  felsic_omni
)

add_executable(felsic_minicpm_chat
  src/minicpm_chat_main.cpp
)

target_link_libraries(felsic_minicpm_chat PRIVATE
  felsic_omni
)
