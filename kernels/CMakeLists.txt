# Copyright (c) 2026 cobra91. All rights reserved.
# Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

add_library(felsic_kernels STATIC
  src/version.cpp
  src/omni_les.cpp
)

target_include_directories(felsic_kernels PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
