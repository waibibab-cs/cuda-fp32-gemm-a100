#pragma once

#include "gemm/types.h"

namespace gemm::v000_naive {

cudaError_t launch(const GemmParams& params);

}  // namespace gemm::v000_naive
