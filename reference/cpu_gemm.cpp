#include "reference/cpu_gemm.h"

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
              int ldc) {
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            float accumulator = 0.0F;
            for (int inner = 0; inner < k; ++inner) {
                accumulator += a[row * lda + inner] * b[inner * ldb + col];
            }
            c[row * ldc + col] = alpha * accumulator + beta * c[row * ldc + col];
        }
    }
}

}  // namespace gemm::reference
