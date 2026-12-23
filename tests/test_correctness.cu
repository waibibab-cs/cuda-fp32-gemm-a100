#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "gemm/gemm.h"
#include "reference/cpu_gemm.h"
#include "reference/cublas_gemm.h"

namespace {

struct Case {
    int m, n, k;
    float alpha = 1.0F, beta = 0.0F;
    int lda = k, ldb = n, ldc = n;
    int b_offset = 0;  // floats before the first logical element
};

constexpr Case kCpuCases[] = {
    {1, 1, 1}, {17, 19, 23}, {31, 7, 15, 0.5F, 0.25F},
    {64, 64, 64}, {127, 65, 33, 1.0F, 1.0F},
};

constexpr Case kCublasCases[] = {
    // Exercise the five v007_F dispatch regimes and both sides of each cutoff.
    {128, 128, 128}, {129, 129, 129}, {256, 256, 256}, {257, 259, 129},
    {384, 384, 384}, {385, 385, 385}, {512, 512, 512}, {513, 515, 257},
    {1024, 1024, 1024}, {1025, 1027, 513}, {3840, 3840, 3840},
    {3841, 3841, 257}, {4096, 4096, 4096}, {4097, 4097, 1025},
    // Reach the >5376 branch in v004_F/v005_0/v005_1 and isolate the N tail.
    {5633, 513, 257}, {4096, 4098, 4096}, {1024, 4096, 1024}, {4096, 1024, 4096},
    {128, 4096, 4096, 1.25F, 0.75F},
    // Separate row padding, odd strides and a misaligned base with aligned strides.
    {128, 128, 128, 1.0F, 0.5F, 144, 160, 160},
    {128, 128, 128, 1.0F, 0.5F, 131, 133, 135},
    {128, 128, 128, 1.0F, 0.5F, 144, 160, 160, 1},
};

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

auto upload(const std::vector<float>& data) {
    float* ptr = nullptr;
    const size_t bytes = data.size() * sizeof(float);
    check_cuda(cudaMalloc(&ptr, bytes), "cudaMalloc");
    std::unique_ptr<float, decltype(&cudaFree)> buffer(ptr, cudaFree);
    check_cuda(cudaMemcpy(ptr, data.data(), bytes, cudaMemcpyHostToDevice), "upload");
    return buffer;
}

bool run_case(const std::string& kernel, const Case& test, cublasHandle_t handle = nullptr) {
    const auto [m, n, k, alpha, beta, lda, ldb, ldc, b_offset] = test;
    std::cout << (handle ? "cuBLAS" : "CPU") << " M=" << m << " N=" << n << " K=" << k
              << " alpha=" << alpha << " beta=" << beta
              << " ld=" << lda << "/" << ldb << "/" << ldc << " b_offset=" << b_offset;

    std::mt19937 generator(2026 + m + n + k);
    std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
    auto random_values = [&](size_t count) {
        std::vector<float> data(count);
        std::generate(data.begin(), data.end(), [&] { return distribution(generator); });
        return data;
    };
    const auto a = random_values(size_t(m) * lda);
    const auto b = random_values(size_t(k) * ldb + b_offset);
    const auto initial_c = random_values(size_t(m) * ldc);
    auto device_a = upload(a);
    auto device_b = upload(b);
    auto device_c = upload(initial_c);
    gemm::GemmParams params{m, n, k, alpha, beta, device_a.get(), device_b.get() + b_offset,
                            device_c.get(), lda, ldb, ldc, nullptr};

    // Both implementations start from exactly the same C, including row padding.
    auto expected = initial_c;
    const size_t bytes = initial_c.size() * sizeof(float);
    if (handle) {
        auto reference_c = upload(initial_c);
        auto reference_params = params;
        reference_params.c = reference_c.get();
        check_cublas(gemm::reference::cublas_gemm(handle, reference_params), "cublasSgemm");
        check_cuda(cudaMemcpy(expected.data(), reference_c.get(), bytes, cudaMemcpyDeviceToHost),
                   "copy cuBLAS result");
    } else {
        gemm::reference::cpu_gemm(m, n, k, alpha, a.data(), lda, b.data() + b_offset, ldb,
                                  beta, expected.data(), ldc);
    }
    check_cuda(gemm::launch(kernel, params), "launch");
    std::vector<float> actual(initial_c.size());
    check_cuda(cudaMemcpy(actual.data(), device_c.get(), bytes, cudaMemcpyDeviceToHost),
               "copy kernel result");

    float max_abs_error = 0.0F, max_rel_error = 0.0F;
    for (size_t i = 0; i < actual.size(); ++i) {
        const bool padding = i % ldc >= size_t(n);
        const float ref = padding ? initial_c[i] : expected[i];
        const float abs_error = std::abs(actual[i] - ref);
        const float rel_error = abs_error / std::max(std::abs(ref), 1.0e-6F);
        if (!std::isfinite(abs_error) ||
            (padding ? abs_error != 0.0F : abs_error > 1.0e-3F && rel_error > 1.0e-3F)) {
            std::cerr << " FAILED " << kernel << " C[" << i / ldc << "," << i % ldc << "]"
                      << (padding ? " (padding)" : "") << " expected=" << ref
                      << " actual=" << actual[i] << '\n';
            return false;
        }
        max_abs_error = std::max(max_abs_error, abs_error);
        max_rel_error = std::max(max_rel_error, rel_error);
    }
    std::cout << " PASSED max_abs_error=" << max_abs_error
              << " max_rel_error=" << max_rel_error << '\n';
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool extended = false;
        std::string kernel;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--extended") {
                extended = true;
            } else if (kernel.empty() && arg.rfind("-", 0) != 0) {
                kernel = arg;
            } else {
                throw std::runtime_error("Usage: gemm_correctness_test [kernel_name] [--extended]");
            }
        }
        if (kernel.empty()) {
            kernel = "v000_naive";
        }
        std::cout << "Testing kernel: " << kernel << '\n';
        bool passed = true;
        for (const Case& test : kCpuCases) {
            passed &= run_case(kernel, test);
        }
        if (extended) {
            cublasHandle_t handle = nullptr;
            check_cublas(cublasCreate(&handle), "cublasCreate");
            std::unique_ptr<cublasContext, decltype(&cublasDestroy)> owner(handle, cublasDestroy);
            for (const Case& test : kCublasCases) {
                passed &= run_case(kernel, test, handle);
            }
        }
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Test error: " << error.what() << '\n';
        return 1;
    }
}
