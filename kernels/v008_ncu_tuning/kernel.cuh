#pragma once

#include <cuda_runtime.h>

#include "gemm/types.h"

namespace gemm::v008_ncu_tuning {

cudaError_t launch_v008_0(const GemmParams& params);
cudaError_t launch_v008_0_fixed_bm16_bn16_bk32_bs256(const GemmParams& params);
cudaError_t launch_v008_0_fixed_bm32_bn32_bk32_bs256(const GemmParams& params);
cudaError_t launch_v008_0_fixed_bm32_bn32_bk16_bs256(const GemmParams& params);
cudaError_t launch_v008_0_fixed_bm64_bn64_bk16_bs256(const GemmParams& params);
cudaError_t launch_v008_0_fixed_bm128_bn128_bk16_bs256(const GemmParams& params);

}  // namespace gemm::v008_ncu_tuning
