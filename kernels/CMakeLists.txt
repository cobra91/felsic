# Copyright (c) 2026 cobra91. All rights reserved.
# Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

set(FELSIC_KERNEL_SOURCES
  src/version.cpp
  src/omni_les.cpp
)

if(FELSIC_ENABLE_CUDA)
  list(APPEND FELSIC_KERNEL_SOURCES
    src/omni_ops.cu
    src/omni_attn.cu
    src/omni_gdn.cu
    src/omni_gdn_tc.cu
    src/omni_full_attn.cu
    src/quant_pack.cu
    src/quant_mmvq_k.cu
    src/quant_mmvq_fp4_iq.cu
    src/quant_gemm_tc.cu
    src/attn_tc.cu
    src/moe_exec.cu
    src/mla_hyper.cu
    src/sampler_spec.cu
    src/klein9b_ops.cu
    src/klein9b_block.cu
    src/klein9b_double_block.cu
    src/vae_cuda_ops.cu
    src/omni_kquant.cu
    src/omni_quant_dispatch.cu
    src/omni_qwen4_ops.cu
    src/omni_qwen4_moe.cu
    src/omni_minicpm_ops.cu
    src/omni_mono_moe.cu
    src/omni_sparse_indexer.cu
    src/omni_dflash2.cu
    src/h3_ops.cu
  )
endif()

add_library(felsic_kernels STATIC
  ${FELSIC_KERNEL_SOURCES}
)

target_include_directories(felsic_kernels PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(FELSIC_ENABLE_CUDA)
  # Default to Ampere (sm_86, RTX 3070/3090), Ada (sm_89, RTX 4060 Ti), and Blackwell (sm_120, RTX 5080).
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "86;89;120" CACHE STRING "Target CUDA SM architectures" FORCE)
  endif()
  set_target_properties(felsic_kernels PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION OFF
  )
  target_compile_definitions(felsic_kernels PUBLIC FELSIC_KERNELS_CUDA=1)
  target_compile_options(felsic_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xptxas=-v>
  )
  target_link_libraries(felsic_kernels PUBLIC CUDA::cudart)
endif()
