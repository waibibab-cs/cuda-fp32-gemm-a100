cmake_minimum_required(VERSION 3.24)

project(gemm_operator LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(GEMM_CUDA_ARCHITECTURES "80" CACHE STRING "CUDA architectures to compile for")
if(NOT GEMM_CUDA_ARCHITECTURES)
    message(FATAL_ERROR "Specify at least one numeric SM80+ target in GEMM_CUDA_ARCHITECTURES.")
endif()
foreach(arch IN LISTS GEMM_CUDA_ARCHITECTURES)
    if(NOT arch MATCHES "^[0-9]+(-real|-virtual)?$" OR arch LESS 80)
        message(FATAL_ERROR "v007/v008 require cp.async. Specify numeric SM80+ targets, e.g. 80 or 80;90.")
    endif()
endforeach()

find_package(CUDAToolkit REQUIRED)

add_library(gemm STATIC
    src/gemm.cpp
    kernels/registry.cu
    kernels/v000_naive/kernel.cu
    kernels/v001_block_tiling/kernel.cu
    kernels/v002_register_tiling/kernel.cu
    kernels/v003_warp_tiling/kernel.cu
    kernels/v004_vectorized_access/kernel.cu
    kernels/v005_bank_conflict_optimization/kernel.cu
    kernels/v006_double_buffer/kernel.cu
    kernels/v007_ampere_async/kernel.cu
    kernels/v008_ncu_tuning/kernel.cu
)
target_include_directories(gemm
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(gemm PUBLIC CUDA::cudart)
set_target_properties(gemm PROPERTIES
    CUDA_ARCHITECTURES "${GEMM_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON
)

add_subdirectory(benchmark)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
