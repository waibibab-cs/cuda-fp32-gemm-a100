#include "kernels/v005_bank_conflict_optimization/kernel.cuh"

#include "kernels/v004_vectorized_access/kernel.cuh"

#include <cstdint>

namespace gemm::v005_bank_conflict_optimization {
namespace {

__host__ __device__ constexpr int square_thread_extent(int thread_count) {
    int extent = 1;
    while (extent * extent < thread_count) {
        ++extent;
    }
    return extent;
}

__device__ __forceinline__ bool is_aligned_16(const void* pointer) {
    return (reinterpret_cast<std::uintptr_t>(pointer) & 0xFU) == 0;
}

// v005.0 changes the per-thread output layout inherited from v004.F: an 8x8
// thread tile becomes four scattered 4x4 subtiles. v005.1 changes only the
// lane-to-(M,N) mapping to a Z-order arrangement, so A and B shared-memory
// reads both satisfy the paired-lane return-packing patterns.
template <int BM, int BN, int BK, int BlockSize, bool ZOrder>
__global__ void gemm_v005_kernel(int m,
                                 int n,
                                 int k,
                                 float alpha,
                                 const float* __restrict__ a,
                                 int lda,
                                 const float* __restrict__ b,
                                 int ldb,
                                 float beta,
                                 float* __restrict__ c,
                                 int ldc) {
    static_assert(BlockSize > 0 && BlockSize <= 1024 && BlockSize % 32 == 0,
                  "BlockSize must contain a whole number of warps");
    constexpr int kThreadExtent = square_thread_extent(BlockSize);
    static_assert(kThreadExtent * kThreadExtent == BlockSize,
                  "the inherited thread tile requires a square logical block");
    static_assert(BM % kThreadExtent == 0 && BN % kThreadExtent == 0,
                  "the logical thread layout must divide the output tile");
    static_assert(BK % 4 == 0 && BN % 4 == 0,
                  "vectorized global loading requires BK and BN divisible by four");

    constexpr int kWarpThreadM = 4;
    constexpr int kWarpThreadN = 8;
    constexpr int kWarpsN = kThreadExtent / kWarpThreadN;
    static_assert(kWarpThreadM * kWarpThreadN == 32,
                  "the warp thread layout must contain 32 threads");
    static_assert(kThreadExtent % kWarpThreadM == 0 &&
                      kThreadExtent % kWarpThreadN == 0,
                  "the warp layout must divide the logical block layout");

    constexpr int TM = BM / kThreadExtent;
    constexpr int TN = BN / kThreadExtent;
    constexpr int kMSubtile = TM >= 4 ? 4 : TM;
    constexpr int kNSubtile = TN >= 4 ? 4 : TN;
    static_assert(TM % kMSubtile == 0 && TN % kNSubtile == 0,
                  "thread tile must split evenly into scattered subtiles");
    constexpr int kSharedBytes = (BM * BK + BK * BN) * sizeof(float);
    static_assert(kSharedBytes <= 48 * 1024,
                  "configuration exceeds the conservative shared-memory limit");

    __shared__ __align__(16) float tile_a[BK][BM];
    __shared__ __align__(16) float tile_b[BK][BN];

    const int linear_thread = threadIdx.x;
    const int warp_id = linear_thread / 32;
    const int lane_id = linear_thread % 32;
    const int warp_m = warp_id / kWarpsN;
    const int warp_n = warp_id % kWarpsN;
    const int lane_m = ZOrder
        ? lane_id % 2 + (lane_id / 16) * 2
        : lane_id / kWarpThreadN;
    const int lane_n = ZOrder
        ? (lane_id % 16) / 2
        : lane_id % kWarpThreadN;
    const int logical_thread_m = warp_m * kWarpThreadM + lane_m;
    const int logical_thread_n = warp_n * kWarpThreadN + lane_n;

    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int thread_row = logical_thread_m * TM;
    const int thread_col = logical_thread_n * TN;

    float accumulators[TM][TN] = {};

    for (int tile_begin = 0; tile_begin < k; tile_begin += BK) {
        constexpr int kAVectorCount = BM * BK / 4;
        for (int vector_index = linear_thread;
             vector_index < kAVectorCount;
             vector_index += BlockSize) {
            const int scalar_index = vector_index * 4;
            const int a_load_row = scalar_index / BK;
            const int a_load_col = scalar_index % BK;
            const int global_row = block_row + a_load_row;
            const int global_col = tile_begin + a_load_col;

            float4 value = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            if (global_row < m && global_col + 3 < k) {
                const float* source = &a[global_row * lda + global_col];
                if (is_aligned_16(source)) {
                    value = *reinterpret_cast<const float4*>(source);
                } else {
                    value = make_float4(source[0], source[1], source[2], source[3]);
                }
            } else if (global_row < m) {
                value.x = global_col + 0 < k ? a[global_row * lda + global_col + 0] : 0.0F;
                value.y = global_col + 1 < k ? a[global_row * lda + global_col + 1] : 0.0F;
                value.z = global_col + 2 < k ? a[global_row * lda + global_col + 2] : 0.0F;
                value.w = global_col + 3 < k ? a[global_row * lda + global_col + 3] : 0.0F;
            }

            tile_a[a_load_col + 0][a_load_row] = value.x;
            tile_a[a_load_col + 1][a_load_row] = value.y;
            tile_a[a_load_col + 2][a_load_row] = value.z;
            tile_a[a_load_col + 3][a_load_row] = value.w;
        }

        constexpr int kBVectorCount = BK * BN / 4;
        for (int vector_index = linear_thread;
             vector_index < kBVectorCount;
             vector_index += BlockSize) {
            const int scalar_index = vector_index * 4;
            const int b_load_row = scalar_index / BN;
            const int b_load_col = scalar_index % BN;
            const int global_row = tile_begin + b_load_row;
            const int global_col = block_col + b_load_col;

            float4 value = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            if (global_row < k && global_col + 3 < n) {
                const float* source = &b[global_row * ldb + global_col];
                if (is_aligned_16(source)) {
                    value = *reinterpret_cast<const float4*>(source);
                } else {
                    value = make_float4(source[0], source[1], source[2], source[3]);
                }
            } else if (global_row < k) {
                value.x = global_col + 0 < n ? b[global_row * ldb + global_col + 0] : 0.0F;
                value.y = global_col + 1 < n ? b[global_row * ldb + global_col + 1] : 0.0F;
                value.z = global_col + 2 < n ? b[global_row * ldb + global_col + 2] : 0.0F;
                value.w = global_col + 3 < n ? b[global_row * ldb + global_col + 3] : 0.0F;
            }

            *reinterpret_cast<float4*>(&tile_b[b_load_row][b_load_col]) = value;
        }
        __syncthreads();

        for (int inner = 0; inner < BK; ++inner) {
            float a_fragment[TM];
            float b_fragment[TN];

            if constexpr (TM % 4 == 0) {
                for (int thread_m = 0; thread_m < TM; thread_m += 4) {
                    int row;
                    if constexpr (TM == 8) {
                        const int warp_row = warp_m * kWarpThreadM * TM;
                        row = warp_row + lane_m * 4 + (thread_m / 4) * kWarpThreadM * 4;
                    } else {
                        row = thread_row + thread_m;
                    }
                    const float4 value =
                        *reinterpret_cast<const float4*>(&tile_a[inner][row]);
                    a_fragment[thread_m + 0] = value.x;
                    a_fragment[thread_m + 1] = value.y;
                    a_fragment[thread_m + 2] = value.z;
                    a_fragment[thread_m + 3] = value.w;
                }
            } else {
                for (int thread_m = 0; thread_m < TM; ++thread_m) {
                    const int row = thread_row +
                        (thread_m / kMSubtile) * kWarpThreadM * kMSubtile +
                        thread_m % kMSubtile;
                    a_fragment[thread_m] = tile_a[inner][row];
                }
            }

            if constexpr (TN % 4 == 0) {
                for (int thread_n = 0; thread_n < TN; thread_n += 4) {
                    int col;
                    if constexpr (TN == 8) {
                        const int warp_col = warp_n * kWarpThreadN * TN;
                        col = warp_col + lane_n * 4 + (thread_n / 4) * kWarpThreadN * 4;
                    } else {
                        col = thread_col + thread_n;
                    }
                    const float4 value =
                        *reinterpret_cast<const float4*>(&tile_b[inner][col]);
                    b_fragment[thread_n + 0] = value.x;
                    b_fragment[thread_n + 1] = value.y;
                    b_fragment[thread_n + 2] = value.z;
                    b_fragment[thread_n + 3] = value.w;
                }
            } else {
                for (int thread_n = 0; thread_n < TN; ++thread_n) {
                    const int col = thread_col +
                        (thread_n / kNSubtile) * kWarpThreadN * kNSubtile +
                        thread_n % kNSubtile;
                    b_fragment[thread_n] = tile_b[inner][col];
                }
            }

            for (int thread_m = 0; thread_m < TM; ++thread_m) {
                for (int thread_n = 0; thread_n < TN; ++thread_n) {
                    accumulators[thread_m][thread_n] +=
                        a_fragment[thread_m] * b_fragment[thread_n];
                }
            }
        }
        __syncthreads();
    }

    if constexpr (TN % 4 == 0) {
        for (int thread_m = 0; thread_m < TM; ++thread_m) {
            int local_row;
            if constexpr (TM == 8) {
                const int warp_row = warp_m * kWarpThreadM * TM;
                local_row = warp_row + lane_m * 4 +
                    (thread_m / 4) * kWarpThreadM * 4 + thread_m % 4;
            } else {
                local_row = thread_row + thread_m;
            }
            const int row = block_row + local_row;
            if (row >= m) {
                continue;
            }
            for (int thread_n = 0; thread_n < TN; thread_n += 4) {
                int local_col;
                if constexpr (TN == 8) {
                    const int warp_col = warp_n * kWarpThreadN * TN;
                    local_col = warp_col + lane_n * 4 +
                        (thread_n / 4) * kWarpThreadN * 4;
                } else {
                    local_col = thread_col + thread_n;
                }
                const int col = block_col + local_col;
                if (col + 3 < n) {
                    float* destination = &c[row * ldc + col];
                    if (is_aligned_16(destination)) {
                        const float4 old_value =
                            *reinterpret_cast<const float4*>(destination);
                        const float4 result = make_float4(
                            alpha * accumulators[thread_m][thread_n + 0] + beta * old_value.x,
                            alpha * accumulators[thread_m][thread_n + 1] + beta * old_value.y,
                            alpha * accumulators[thread_m][thread_n + 2] + beta * old_value.z,
                            alpha * accumulators[thread_m][thread_n + 3] + beta * old_value.w);
                        *reinterpret_cast<float4*>(destination) = result;
                    } else {
                        for (int offset = 0; offset < 4; ++offset) {
                            destination[offset] =
                                alpha * accumulators[thread_m][thread_n + offset] +
                                beta * destination[offset];
                        }
                    }
                } else {
                    for (int offset = 0; offset < 4; ++offset) {
                        if (col + offset < n) {
                            const int output_index = row * ldc + col + offset;
                            c[output_index] =
                                alpha * accumulators[thread_m][thread_n + offset] +
                                beta * c[output_index];
                        }
                    }
                }
            }
        }
    } else {
        for (int thread_m = 0; thread_m < TM; ++thread_m) {
            const int local_row = thread_row + thread_m;
            const int row = block_row + local_row;
            for (int thread_n = 0; thread_n < TN; ++thread_n) {
                const int local_col = thread_col + thread_n;
                const int col = block_col + local_col;
                if (row < m && col < n) {
                    const int output_index = row * ldc + col;
                    c[output_index] =
                        alpha * accumulators[thread_m][thread_n] + beta * c[output_index];
                }
            }
        }
    }
}

template <int BM, int BN, int BK, int BlockSize, bool ZOrder>
cudaError_t launch_v005_tiled(const GemmParams& params) {
    const dim3 block(BlockSize);
    const dim3 grid((params.n + BN - 1) / BN,
                    (params.m + BM - 1) / BM);
    gemm_v005_kernel<BM, BN, BK, BlockSize, ZOrder><<<grid, block, 0, params.stream>>>(
        params.m,
        params.n,
        params.k,
        params.alpha,
        params.a,
        params.lda,
        params.b,
        params.ldb,
        params.beta,
        params.c,
        params.ldc);
    return cudaGetLastError();
}

}  // namespace

cudaError_t launch_v005_0_fixed_bm128_bn128_bk8_bs256(const GemmParams& params) {
    return launch_v005_tiled<128, 128, 8, 256, false>(params);
}

cudaError_t launch_v005_0(const GemmParams& params) {
    if (params.m <= 128 && params.n <= 128 && params.k <= 128) {
        return v004_vectorized_access::launch_v004_f_bm16_bn16_bk32_bs256(params);
    }
    if (params.m <= 512 && params.n <= 512 && params.k <= 512) {
        return v004_vectorized_access::launch_v004_f_bm32_bn32_bk32_bs256(params);
    }
    if (params.m <= 5376 && params.n <= 5376 && params.k <= 5376) {
        return v004_vectorized_access::launch_v004_f_bm64_bn64_bk16_bs256(params);
    }
    return launch_v005_0_fixed_bm128_bn128_bk8_bs256(params);
}

cudaError_t launch_v005_1_fixed_bm128_bn128_bk8_bs256(const GemmParams& params) {
    return launch_v005_tiled<128, 128, 8, 256, true>(params);
}

cudaError_t launch_v005_1(const GemmParams& params) {
    if (params.m <= 5376 && params.n <= 5376 && params.k <= 5376) {
        return launch_v005_0(params);
    }
    return launch_v005_1_fixed_bm128_bn128_bk8_bs256(params);
}

cudaError_t launch_v005_f_bm16_bn16_bk8_bs256(const GemmParams& params) {
    return launch_v005_tiled<16, 16, 8, 256, true>(params);
}

cudaError_t launch_v005_f_bm16_bn16_bk16_bs256(const GemmParams& params) {
    return launch_v005_tiled<16, 16, 16, 256, true>(params);
}

cudaError_t launch_v005_f_bm16_bn16_bk32_bs256(const GemmParams& params) {
    return launch_v005_tiled<16, 16, 32, 256, true>(params);
}

cudaError_t launch_v005_f_bm32_bn32_bk8_bs256(const GemmParams& params) {
    return launch_v005_tiled<32, 32, 8, 256, true>(params);
}

cudaError_t launch_v005_f_bm32_bn32_bk16_bs256(const GemmParams& params) {
    return launch_v005_tiled<32, 32, 16, 256, true>(params);
}

cudaError_t launch_v005_f_bm32_bn32_bk32_bs256(const GemmParams& params) {
    return launch_v005_tiled<32, 32, 32, 256, true>(params);
}

cudaError_t launch_v005_f_bm64_bn64_bk8_bs256(const GemmParams& params) {
    return launch_v005_tiled<64, 64, 8, 256, true>(params);
}

cudaError_t launch_v005_f_bm64_bn64_bk16_bs256(const GemmParams& params) {
    return launch_v005_tiled<64, 64, 16, 256, true>(params);
}

cudaError_t launch_v005_f_bm64_bn64_bk32_bs256(const GemmParams& params) {
    return launch_v005_tiled<64, 64, 32, 256, true>(params);
}

cudaError_t launch_v005_f_bm128_bn128_bk8_bs256(const GemmParams& params) {
    return launch_v005_tiled<128, 128, 8, 256, true>(params);
}

cudaError_t launch_v005_f_bm128_bn128_bk16_bs256(const GemmParams& params) {
    return launch_v005_tiled<128, 128, 16, 256, true>(params);
}

cudaError_t launch_v005_f_bm128_bn128_bk32_bs256(const GemmParams& params) {
    return launch_v005_tiled<128, 128, 32, 256, true>(params);
}

cudaError_t launch_v005_f(const GemmParams& params) {
    if (params.m <= 128 && params.n <= 128 && params.k <= 128) {
        return launch_v005_f_bm16_bn16_bk32_bs256(params);
    }
    if (params.m <= 512 && params.n <= 512 && params.k <= 512) {
        return launch_v005_f_bm32_bn32_bk32_bs256(params);
    }
    if (params.m <= 4864 && params.n <= 4864 && params.k <= 4864) {
        return launch_v005_f_bm64_bn64_bk16_bs256(params);
    }
    return launch_v005_f_bm128_bn128_bk32_bs256(params);
}

}  // namespace gemm::v005_bank_conflict_optimization
