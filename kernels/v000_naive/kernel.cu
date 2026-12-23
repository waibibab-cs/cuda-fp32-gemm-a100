#include "kernels/v000_naive/kernel.cuh"

namespace gemm::v000_naive {
namespace {

__global__ void gemm_kernel(int m,
                            int n,
                            int k,
                            float alpha,
                            const float* __restrict__ a,
                            int lda,
                            const float* __restrict__ b,
                            int ldb,
                            float beta,
                            float* __restrict__ c,
                            int ldc) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) {
        return;
    }

    float accumulator = 0.0F;
    for (int inner = 0; inner < k; ++inner) {
        accumulator += a[row * lda + inner] * b[inner * ldb + col];
    }
    const int output_index = row * ldc + col;
    c[output_index] = alpha * accumulator + beta * c[output_index];
}

}  // namespace

cudaError_t launch(const GemmParams& params) {
    constexpr dim3 block(16, 16);
    const dim3 grid((params.n + block.x - 1) / block.x,
                    (params.m + block.y - 1) / block.y);
    gemm_kernel<<<grid, block, 0, params.stream>>>(params.m,
                                                   params.n,
                                                   params.k,
                                                   params.alpha,
                                                   params.a,
                                                   params.lda,
                                                   params.b,
                                                   params.ldb,
                                                   params.beta,
                                                   params.c,
                                                   params.ldc);
    return cudaGetLastError();
}

}  // namespace gemm::v000_naive
