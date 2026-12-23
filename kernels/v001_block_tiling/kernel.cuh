#pragma once

#include "gemm/types.h"

namespace gemm::v001_block_tiling {

// All v001 block-tiling launchers are declared in this file. Future versions
// should be added here instead of creating new files.
cudaError_t launch_v001_0(const GemmParams& params);
cudaError_t launch_v001_0_tile8(const GemmParams& params);
cudaError_t launch_v001_0_tile16(const GemmParams& params);
cudaError_t launch_v001_0_tile32(const GemmParams& params);

cudaError_t launch_v001_1(const GemmParams& params);
cudaError_t launch_v001_1_bm32_bn32_bk8(const GemmParams& params);
cudaError_t launch_v001_1_bm32_bn32_bk32(const GemmParams& params);
cudaError_t launch_v001_1_bm64_bn64_bk16(const GemmParams& params);

cudaError_t launch_v001_f_bm16_bn16_bk8_bs256(const GemmParams& params);
cudaError_t launch_v001_f_bm16_bn16_bk16_bs256(const GemmParams& params);
cudaError_t launch_v001_f_bm32_bn32_bk8_bs256(const GemmParams& params);
cudaError_t launch_v001_f_bm32_bn32_bk16_bs256(const GemmParams& params);
cudaError_t launch_v001_f_bm32_bn32_bk32_bs256(const GemmParams& params);
cudaError_t launch_v001_f_bm64_bn64_bk8_bs256(const GemmParams& params);
cudaError_t launch_v001_f_bm64_bn64_bk16_bs256(const GemmParams& params);
cudaError_t launch_v001_f_bm64_bn64_bk32_bs256(const GemmParams& params);
cudaError_t launch_v001_f_bm128_bn128_bk8_bs256(const GemmParams& params);
cudaError_t launch_v001_f_bm128_bn128_bk16_bs256(const GemmParams& params);
cudaError_t launch_v001_f_bm16_bn16_bk8_bs64(const GemmParams& params);
cudaError_t launch_v001_f_bm16_bn16_bk16_bs64(const GemmParams& params);
cudaError_t launch_v001_f_bm16_bn16_bk32_bs64(const GemmParams& params);
cudaError_t launch_v001_f_bm16_bn16_bk32_bs256(const GemmParams& params);
cudaError_t launch_v001_f_bm32_bn32_bk8_bs64(const GemmParams& params);
cudaError_t launch_v001_f_bm32_bn32_bk16_bs64(const GemmParams& params);
cudaError_t launch_v001_f_bm32_bn32_bk32_bs64(const GemmParams& params);
cudaError_t launch_v001_f_bm64_bn64_bk8_bs64(const GemmParams& params);
cudaError_t launch_v001_f_bm64_bn64_bk16_bs64(const GemmParams& params);
cudaError_t launch_v001_f_bm64_bn64_bk32_bs64(const GemmParams& params);
cudaError_t launch_v001_f_bm128_bn128_bk8_bs64(const GemmParams& params);
cudaError_t launch_v001_f_bm128_bn128_bk16_bs64(const GemmParams& params);
cudaError_t launch_v001_f_bm128_bn128_bk32_bs64(const GemmParams& params);
cudaError_t launch_v001_f_bm128_bn128_bk32_bs256(const GemmParams& params);
cudaError_t launch_v001_f_previous(const GemmParams& params);
cudaError_t launch_v001_f(const GemmParams& params);

}  // namespace gemm::v001_block_tiling
