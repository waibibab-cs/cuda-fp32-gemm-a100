#pragma once

#include <cuda_runtime_api.h>

namespace gemm {

struct GemmParams {
    int m = 0;
    int n = 0;
    int k = 0;

    float alpha = 1.0F;
    float beta = 0.0F;

    const float* a = nullptr;
    const float* b = nullptr;
    float* c = nullptr;

    // Row-major leading dimensions. Normally lda=k, ldb=n, ldc=n.
    int lda = 0;
    int ldb = 0;
    int ldc = 0;

    cudaStream_t stream = nullptr;
};

}  // namespace gemm
