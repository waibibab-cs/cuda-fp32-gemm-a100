#include "kernels/v003_warp_tiling/kernel.cuh"

namespace gemm::v003_warp_tiling {
namespace {

__host__ __device__ constexpr int square_thread_extent(int thread_count) {
    int extent = 1;
    while (extent * extent < thread_count) {
        ++extent;
    }
    return extent;
}

// v003.0 changes only the logical compute mapping of v002.F. Each warp uses a
// 4 x 8 thread layout instead of the implicit 2 x 16 layout produced by a
// 16 x 16 CUDA block. Shared-memory loading and per-thread register tiling are
// otherwise unchanged.
template <int BM, int BN, int BK, int BlockSize>
__global__ void gemm_v003_0_kernel(int m,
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

    constexpr int kWarpThreadM = 4;
    constexpr int kWarpThreadN = 8;
    constexpr int kWarpsM = kThreadExtent / kWarpThreadM;
    constexpr int kWarpsN = kThreadExtent / kWarpThreadN;
    static_assert(kWarpThreadM * kWarpThreadN == 32,
                  "the warp thread layout must contain 32 threads");
    static_assert(kThreadExtent % kWarpThreadM == 0 &&
                      kThreadExtent % kWarpThreadN == 0,
                  "the warp layout must divide the logical block layout");
    static_assert(kWarpsM * kWarpsN == BlockSize / 32,
                  "the warp grid must cover the whole thread block");

    constexpr int TM = BM / kThreadExtent;
    constexpr int TN = BN / kThreadExtent;
    constexpr int kSharedBytes = (BM * BK + BK * BN) * sizeof(float);
    static_assert(kSharedBytes <= 48 * 1024,
                  "configuration exceeds the conservative shared-memory limit");

    __shared__ float tile_a[BM][BK];
    __shared__ float tile_b[BK][BN];

    // Step 1: derive the 4 x 8 in-warp mapping and the warp's position in the
    // 4 x 2 block-level warp grid. The resulting logical block remains 16 x 16.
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

    // Step 2: retain v002.F's shared-memory loading and register-fragment
    // outer product; only thread_row/thread_col use the new warp mapping.
    for (int tile_begin = 0; tile_begin < k; tile_begin += BK) {
        for (int a_index = linear_thread; a_index < BM * BK; a_index += BlockSize) {
            const int a_load_row = a_index / BK;
            const int a_load_col = a_index % BK;
            const int global_row = block_row + a_load_row;
            const int global_col = tile_begin + a_load_col;
            tile_a[a_load_row][a_load_col] =
                (global_row < m && global_col < k) ? a[global_row * lda + global_col] : 0.0F;
        }
        for (int b_index = linear_thread; b_index < BK * BN; b_index += BlockSize) {
            const int b_load_row = b_index / BN;
            const int b_load_col = b_index % BN;
            const int global_row = tile_begin + b_load_row;
            const int global_col = block_col + b_load_col;
            tile_b[b_load_row][b_load_col] =
                (global_row < k && global_col < n) ? b[global_row * ldb + global_col] : 0.0F;
        }
        __syncthreads();

        for (int inner = 0; inner < BK; ++inner) {
            float a_fragment[TM];
            float b_fragment[TN];

            for (int thread_m = 0; thread_m < TM; ++thread_m) {
                a_fragment[thread_m] = tile_a[thread_row + thread_m][inner];
            }
            for (int thread_n = 0; thread_n < TN; ++thread_n) {
                b_fragment[thread_n] = tile_b[inner][thread_col + thread_n];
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

    // Step 3: write the per-thread TM x TN accumulator tile back to C.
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

template <int BM, int BN, int BK, int BlockSize>
cudaError_t launch_v003_0_tiled(const GemmParams& params) {
    const dim3 block(BlockSize);
    const dim3 grid((params.n + BN - 1) / BN,
                    (params.m + BM - 1) / BM);
    gemm_v003_0_kernel<BM, BN, BK, BlockSize><<<grid, block, 0, params.stream>>>(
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

cudaError_t launch_v003_0(const GemmParams& params) {
    if (params.m <= 384 && params.n <= 384 && params.k <= 384) {
        return launch_v003_0_tiled<16, 16, 16, 256>(params);
    }
    if (params.m <= 1536 && params.n <= 1536 && params.k <= 1536) {
        return launch_v003_0_tiled<64, 64, 32, 256>(params);
    }
    return launch_v003_0_tiled<128, 128, 32, 256>(params);
}

cudaError_t launch_v003_f_bm16_bn16_bk8_bs256(const GemmParams& params) {
    return launch_v003_0_tiled<16, 16, 8, 256>(params);
}

cudaError_t launch_v003_f_bm16_bn16_bk16_bs256(const GemmParams& params) {
    return launch_v003_0_tiled<16, 16, 16, 256>(params);
}

cudaError_t launch_v003_f_bm16_bn16_bk32_bs256(const GemmParams& params) {
    return launch_v003_0_tiled<16, 16, 32, 256>(params);
}

cudaError_t launch_v003_f_bm32_bn32_bk8_bs256(const GemmParams& params) {
    return launch_v003_0_tiled<32, 32, 8, 256>(params);
}

cudaError_t launch_v003_f_bm32_bn32_bk16_bs256(const GemmParams& params) {
    return launch_v003_0_tiled<32, 32, 16, 256>(params);
}

cudaError_t launch_v003_f_bm32_bn32_bk32_bs256(const GemmParams& params) {
    return launch_v003_0_tiled<32, 32, 32, 256>(params);
}

cudaError_t launch_v003_f_bm64_bn64_bk8_bs256(const GemmParams& params) {
    return launch_v003_0_tiled<64, 64, 8, 256>(params);
}

cudaError_t launch_v003_f_bm64_bn64_bk16_bs256(const GemmParams& params) {
    return launch_v003_0_tiled<64, 64, 16, 256>(params);
}

cudaError_t launch_v003_f_bm64_bn64_bk32_bs256(const GemmParams& params) {
    return launch_v003_0_tiled<64, 64, 32, 256>(params);
}

cudaError_t launch_v003_f_bm128_bn128_bk8_bs256(const GemmParams& params) {
    return launch_v003_0_tiled<128, 128, 8, 256>(params);
}

cudaError_t launch_v003_f_bm128_bn128_bk16_bs256(const GemmParams& params) {
    return launch_v003_0_tiled<128, 128, 16, 256>(params);
}

cudaError_t launch_v003_f_bm128_bn128_bk32_bs256(const GemmParams& params) {
    return launch_v003_0_tiled<128, 128, 32, 256>(params);
}

cudaError_t launch_v003_f(const GemmParams& params) {
    if (params.m <= 256 && params.n <= 256 && params.k <= 256) {
        return launch_v003_0_tiled<16, 16, 16, 256>(params);
    }
    if (params.m <= 384 && params.n <= 384 && params.k <= 384) {
        return launch_v003_0_tiled<32, 32, 8, 256>(params);
    }
    if (params.m <= 896 && params.n <= 896 && params.k <= 896) {
        return launch_v003_0_tiled<64, 64, 32, 256>(params);
    }
    return launch_v003_0_tiled<128, 128, 32, 256>(params);
}

}  // namespace gemm::v003_warp_tiling
