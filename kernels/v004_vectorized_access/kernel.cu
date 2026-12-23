#include "kernels/v004_vectorized_access/kernel.cuh"

#include <cstdint>

namespace gemm::v004_vectorized_access {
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

// v004.0 inherits v003.F's 4 x 8 warp mapping and dispatch parameters. It
// vectorizes every naturally contiguous 4-float transfer while retaining a
// scalar fallback for unaligned addresses, matrix tails, and TM/TN < 4.
template <int BM, int BN, int BK, int BlockSize>
__global__ void gemm_v004_0_kernel(int m,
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
    constexpr int kSharedBytes = (BM * BK + BK * BN) * sizeof(float);
    static_assert(kSharedBytes <= 48 * 1024,
                  "configuration exceeds the conservative shared-memory limit");

    // A is transposed in shared memory so each thread's M fragment is
    // contiguous. B retains its row-major shared-memory layout.
    __shared__ __align__(16) float tile_a[BK][BM];
    __shared__ __align__(16) float tile_b[BK][BN];

    const int linear_thread = threadIdx.x;
    const int warp_id = linear_thread / 32;
    const int lane_id = linear_thread % 32;
    const int warp_m = warp_id / kWarpsN;
    const int warp_n = warp_id % kWarpsN;
    const int lane_m = lane_id / kWarpThreadN;
    const int lane_n = lane_id % kWarpThreadN;
    const int logical_thread_m = warp_m * kWarpThreadM + lane_m;
    const int logical_thread_n = warp_n * kWarpThreadN + lane_n;

    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int thread_row = logical_thread_m * TM;
    const int thread_col = logical_thread_n * TN;

    float accumulators[TM][TN] = {};

    for (int tile_begin = 0; tile_begin < k; tile_begin += BK) {
        // A: one 128-bit global load followed by four scalar transposed STS.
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

        // B: both the global load and the contiguous shared-memory store use
        // 128-bit vector instructions when the source is aligned and in range.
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
                    const float4 value = *reinterpret_cast<const float4*>(
                        &tile_a[inner][thread_row + thread_m]);
                    a_fragment[thread_m + 0] = value.x;
                    a_fragment[thread_m + 1] = value.y;
                    a_fragment[thread_m + 2] = value.z;
                    a_fragment[thread_m + 3] = value.w;
                }
            } else {
                for (int thread_m = 0; thread_m < TM; ++thread_m) {
                    a_fragment[thread_m] = tile_a[inner][thread_row + thread_m];
                }
            }

            if constexpr (TN % 4 == 0) {
                for (int thread_n = 0; thread_n < TN; thread_n += 4) {
                    const float4 value = *reinterpret_cast<const float4*>(
                        &tile_b[inner][thread_col + thread_n]);
                    b_fragment[thread_n + 0] = value.x;
                    b_fragment[thread_n + 1] = value.y;
                    b_fragment[thread_n + 2] = value.z;
                    b_fragment[thread_n + 3] = value.w;
                }
            } else {
                for (int thread_n = 0; thread_n < TN; ++thread_n) {
                    b_fragment[thread_n] = tile_b[inner][thread_col + thread_n];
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

    // TN=4/8 configurations vectorize the C read-modify-write. Small tiles
    // keep the original scalar path because each thread owns fewer elements.
    if constexpr (TN % 4 == 0) {
        for (int thread_m = 0; thread_m < TM; ++thread_m) {
            const int row = block_row + thread_row + thread_m;
            if (row >= m) {
                continue;
            }
            for (int thread_n = 0; thread_n < TN; thread_n += 4) {
                const int col = block_col + thread_col + thread_n;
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
            const int row = block_row + thread_row + thread_m;
            for (int thread_n = 0; thread_n < TN; ++thread_n) {
                const int col = block_col + thread_col + thread_n;
                if (row < m && col < n) {
                    const int output_index = row * ldc + col;
                    c[output_index] =
                        alpha * accumulators[thread_m][thread_n] + beta * c[output_index];
                }
            }
        }
    }
}

template <int BM, int BN, int BK, int BlockSize>
cudaError_t launch_v004_0_tiled(const GemmParams& params) {
    const dim3 block(BlockSize);
    const dim3 grid((params.n + BN - 1) / BN,
                    (params.m + BM - 1) / BM);
    gemm_v004_0_kernel<BM, BN, BK, BlockSize><<<grid, block, 0, params.stream>>>(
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

cudaError_t launch_v004_0(const GemmParams& params) {
    if (params.m <= 256 && params.n <= 256 && params.k <= 256) {
        return launch_v004_0_tiled<16, 16, 16, 256>(params);
    }
    if (params.m <= 384 && params.n <= 384 && params.k <= 384) {
        return launch_v004_0_tiled<32, 32, 8, 256>(params);
    }
    if (params.m <= 896 && params.n <= 896 && params.k <= 896) {
        return launch_v004_0_tiled<64, 64, 32, 256>(params);
    }
    return launch_v004_0_tiled<128, 128, 32, 256>(params);
}

cudaError_t launch_v004_f_bm16_bn16_bk8_bs256(const GemmParams& params) {
    return launch_v004_0_tiled<16, 16, 8, 256>(params);
}

cudaError_t launch_v004_f_bm16_bn16_bk16_bs256(const GemmParams& params) {
    return launch_v004_0_tiled<16, 16, 16, 256>(params);
}

cudaError_t launch_v004_f_bm16_bn16_bk32_bs256(const GemmParams& params) {
    return launch_v004_0_tiled<16, 16, 32, 256>(params);
}

cudaError_t launch_v004_f_bm32_bn32_bk8_bs256(const GemmParams& params) {
    return launch_v004_0_tiled<32, 32, 8, 256>(params);
}

cudaError_t launch_v004_f_bm32_bn32_bk16_bs256(const GemmParams& params) {
    return launch_v004_0_tiled<32, 32, 16, 256>(params);
}

cudaError_t launch_v004_f_bm32_bn32_bk32_bs256(const GemmParams& params) {
    return launch_v004_0_tiled<32, 32, 32, 256>(params);
}

cudaError_t launch_v004_f_bm64_bn64_bk8_bs256(const GemmParams& params) {
    return launch_v004_0_tiled<64, 64, 8, 256>(params);
}

cudaError_t launch_v004_f_bm64_bn64_bk16_bs256(const GemmParams& params) {
    return launch_v004_0_tiled<64, 64, 16, 256>(params);
}

cudaError_t launch_v004_f_bm64_bn64_bk32_bs256(const GemmParams& params) {
    return launch_v004_0_tiled<64, 64, 32, 256>(params);
}

cudaError_t launch_v004_f_bm128_bn128_bk8_bs256(const GemmParams& params) {
    return launch_v004_0_tiled<128, 128, 8, 256>(params);
}

cudaError_t launch_v004_f_bm128_bn128_bk16_bs256(const GemmParams& params) {
    return launch_v004_0_tiled<128, 128, 16, 256>(params);
}

cudaError_t launch_v004_f_bm128_bn128_bk32_bs256(const GemmParams& params) {
    return launch_v004_0_tiled<128, 128, 32, 256>(params);
}

cudaError_t launch_v004_f(const GemmParams& params) {
    if (params.m <= 128 && params.n <= 128 && params.k <= 128) {
        return launch_v004_0_tiled<16, 16, 32, 256>(params);
    }
    if (params.m <= 512 && params.n <= 512 && params.k <= 512) {
        return launch_v004_0_tiled<32, 32, 32, 256>(params);
    }
    if (params.m <= 5376 && params.n <= 5376 && params.k <= 5376) {
        return launch_v004_0_tiled<64, 64, 16, 256>(params);
    }
    return launch_v004_0_tiled<128, 128, 8, 256>(params);
}

}  // namespace gemm::v004_vectorized_access
