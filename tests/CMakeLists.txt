add_executable(gemm_correctness_test
    test_correctness.cu
    ${PROJECT_SOURCE_DIR}/reference/cpu_gemm.cpp
    ${PROJECT_SOURCE_DIR}/reference/cublas_gemm.cu
)
target_include_directories(gemm_correctness_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(gemm_correctness_test PRIVATE gemm CUDA::cudart CUDA::cublas)
set_target_properties(gemm_correctness_test PROPERTIES
    CUDA_ARCHITECTURES "${GEMM_CUDA_ARCHITECTURES}"
)

foreach(kernel IN ITEMS
        v000_naive v001_0 v001_1 v001_F v002_0 v002_F v003_0 v003_F
        v004_0 v004_F v005_0 v005_1 v005_F v006_0 v006_1 v006_F
        v007_0 v007_F v008_0)
    add_test(NAME gemm_${kernel}_correctness COMMAND gemm_correctness_test ${kernel} --extended)
    set_tests_properties(gemm_${kernel}_correctness PROPERTIES LABELS gpu RESOURCE_LOCK gpu)
endforeach()

add_test(NAME list_kernels COMMAND gemm_benchmark --list-kernels)
set_tests_properties(list_kernels PROPERTIES PASS_REGULAR_EXPRESSION "v007_F")
