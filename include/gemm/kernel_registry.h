#pragma once

#include <string_view>
#include <vector>

#include "gemm/types.h"

namespace gemm {

using KernelLauncher = cudaError_t (*)(const GemmParams& params);

struct KernelInfo {
    std::string_view name;
    std::string_view description;
    KernelLauncher launch;
};

const std::vector<KernelInfo>& available_kernels();
const KernelInfo* find_kernel(std::string_view name);

}  // namespace gemm
