#include "reference/cublas_gemm.h"

namespace gemm::reference {

cublasStatus_t cublas_gemm(cublasHandle_t handle, const GemmParams& params) {
    cublasStatus_t status = cublasSetStream(handle, params.stream);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return status;
    }

    // For row-major matrices: C^T = B^T * A^T. The same memory is interpreted
    // as column-major without physically transposing it.
    return cublasSgemm(handle,
                       CUBLAS_OP_N,
                       CUBLAS_OP_N,
                       params.n,
                       params.m,
                       params.k,
                       &params.alpha,
                       params.b,
                       params.ldb,
                       params.a,
                       params.lda,
                       &params.beta,
                       params.c,
                       params.ldc);
}

}  // namespace gemm::reference
