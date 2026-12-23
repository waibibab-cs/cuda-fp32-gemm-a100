#pragma once

#include <string_view>

#include "gemm/types.h"

namespace gemm {

// Validates parameters and launches the selected kernel asynchronously.
cudaError_t launch(std::string_view kernel_name, const GemmParams& params);

}  // namespace gemm
