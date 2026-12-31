# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

add_library(felsic_llm STATIC
  src/strata_engine.cpp
)

target_include_directories(felsic_llm PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(FELSIC_BUILD_STRATA AND TARGET strata_engine)
  target_compile_definitions(felsic_llm PRIVATE FELSIC_HAS_INPROCESS_STRATA=1)
  target_link_libraries(felsic_llm PRIVATE strata_engine)
elseif(FELSIC_BUILD_STRATA)
  message(WARNING "FELSIC_BUILD_STRATA=ON but target 'strata_engine' was not found; building without in-process Strata.")
endif()
