#include "gemm/gemm.h"

#include "gemm/kernel_registry.h"

namespace gemm {

cudaError_t launch(std::string_view kernel_name, const GemmParams& params) {
    if (params.m <= 0 || params.n <= 0 || params.k <= 0 ||
        params.a == nullptr || params.b == nullptr || params.c == nullptr ||
        params.lda < params.k || params.ldb < params.n || params.ldc < params.n) {
        return cudaErrorInvalidValue;
    }

    const KernelInfo* kernel = find_kernel(kernel_name);
    if (kernel == nullptr) {
        return cudaErrorInvalidValue;
    }
    return kernel->launch(params);
}

}  // namespace gemm
