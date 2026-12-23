#pragma once

#include <cublas_v2.h>

#include "gemm/types.h"

namespace gemm::reference {

// Runs row-major GEMM by evaluating the transposed product with column-major cuBLAS.
cublasStatus_t cublas_gemm(cublasHandle_t handle, const GemmParams& params);

}  // namespace gemm::reference
