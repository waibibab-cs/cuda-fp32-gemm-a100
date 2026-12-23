add_executable(gemm_benchmark
    gemm_benchmark.cu
    ${PROJECT_SOURCE_DIR}/reference/cublas_gemm.cu
)
target_include_directories(gemm_benchmark PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(gemm_benchmark PRIVATE gemm CUDA::cudart CUDA::cublas)
set_target_properties(gemm_benchmark PROPERTIES
    CUDA_ARCHITECTURES "${GEMM_CUDA_ARCHITECTURES}"
)
