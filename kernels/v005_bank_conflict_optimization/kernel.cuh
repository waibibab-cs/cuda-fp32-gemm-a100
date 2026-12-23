#pragma once

#include <cuda_runtime.h>

#include "gemm/types.h"

namespace gemm::v005_bank_conflict_optimization {

cudaError_t launch_v005_0(const GemmParams& params);
cudaError_t launch_v005_0_fixed_bm128_bn128_bk8_bs256(const GemmParams& params);
cudaError_t launch_v005_1(const GemmParams& params);
cudaError_t launch_v005_1_fixed_bm128_bn128_bk8_bs256(const GemmParams& params);
cudaError_t launch_v005_f_bm16_bn16_bk8_bs256(const GemmParams& params);
cudaError_t launch_v005_f_bm16_bn16_bk16_bs256(const GemmParams& params);
cudaError_t launch_v005_f_bm16_bn16_bk32_bs256(const GemmParams& params);
cudaError_t launch_v005_f_bm32_bn32_bk8_bs256(const GemmParams& params);
cudaError_t launch_v005_f_bm32_bn32_bk16_bs256(const GemmParams& params);
cudaError_t launch_v005_f_bm32_bn32_bk32_bs256(const GemmParams& params);
cudaError_t launch_v005_f_bm64_bn64_bk8_bs256(const GemmParams& params);
cudaError_t launch_v005_f_bm64_bn64_bk16_bs256(const GemmParams& params);
cudaError_t launch_v005_f_bm64_bn64_bk32_bs256(const GemmParams& params);
cudaError_t launch_v005_f_bm128_bn128_bk8_bs256(const GemmParams& params);
cudaError_t launch_v005_f_bm128_bn128_bk16_bs256(const GemmParams& params);
cudaError_t launch_v005_f_bm128_bn128_bk32_bs256(const GemmParams& params);
cudaError_t launch_v005_f(const GemmParams& params);

}  // namespace gemm::v005_bank_conflict_optimization
