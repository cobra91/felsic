# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

add_library(felsic_video STATIC
  src/h3_loader.cpp
)

target_include_directories(felsic_video PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
