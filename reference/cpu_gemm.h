#pragma once

namespace gemm::reference {

void cpu_gemm(int m,
              int n,
              int k,
              float alpha,
              const float* a,
              int lda,
              const float* b,
              int ldb,
              float beta,
              float* c,
              int ldc);

}  // namespace gemm::reference
