#include "kernels/v001_block_tiling/kernel.cuh"

namespace gemm::v001_block_tiling {
namespace {

// Keep the v001_0 implementation unchanged: one thread computes one output.
template <int TileSize>
__global__ void gemm_v001_0_kernel(int m,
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
    static_assert(TileSize * TileSize <= 1024, "tile requires too many threads per block");
    static_assert(2 * TileSize * TileSize * sizeof(float) <= 48 * 1024,
                  "tile exceeds the conservative per-block shared-memory limit");

    __shared__ float tile_a[TileSize][TileSize];
    __shared__ float tile_b[TileSize][TileSize];

    const int local_col = threadIdx.x;
    const int local_row = threadIdx.y;
    const int col = blockIdx.x * TileSize + local_col;
    const int row = blockIdx.y * TileSize + local_row;

    float accumulator = 0.0F;
    for (int tile_begin = 0; tile_begin < k; tile_begin += TileSize) {
        const int a_col = tile_begin + local_col;
        const int b_row = tile_begin + local_row;

        tile_a[local_row][local_col] =
            (row < m && a_col < k) ? a[row * lda + a_col] : 0.0F;
        tile_b[local_row][local_col] =
            (b_row < k && col < n) ? b[b_row * ldb + col] : 0.0F;
        __syncthreads();

        for (int inner = 0; inner < TileSize; ++inner) {
            accumulator += tile_a[local_row][inner] * tile_b[inner][local_col];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        const int output_index = row * ldc + col;
        c[output_index] = alpha * accumulator + beta * c[output_index];
    }
}

template <int TileSize>
cudaError_t launch_v001_0_tiled(const GemmParams& params) {
    const dim3 block(TileSize, TileSize);
    const dim3 grid((params.n + TileSize - 1) / TileSize,
                    (params.m + TileSize - 1) / TileSize);
    gemm_v001_0_kernel<TileSize><<<grid, block, 0, params.stream>>>(params.m,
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

__host__ __device__ constexpr int square_thread_extent(int thread_count) {
    int extent = 1;
    while (extent * extent < thread_count) {
        ++extent;
    }
    return extent;
}

// v001_1 receives the output tile and the total number of threads per block.
// The current compute mapping arranges those threads as a square and derives
// each thread's TM x TN output tile from that internal two-dimensional layout.
template <int BM, int BN, int BK, int BlockSize>
__global__ void gemm_v001_1_kernel(int m,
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
    static_assert(BlockSize > 0 && BlockSize <= 1024,
                  "BlockSize must be a valid number of threads per block");
    constexpr int kThreadExtent = square_thread_extent(BlockSize);
    static_assert(kThreadExtent * kThreadExtent == BlockSize,
                  "the current compute mapping requires a square thread count");
    static_assert(BM % kThreadExtent == 0 && BN % kThreadExtent == 0,
                  "the derived square thread layout must divide the output tile");
    constexpr int kThreadCount = BlockSize;
    constexpr int TM = BM / kThreadExtent;
    constexpr int TN = BN / kThreadExtent;
    constexpr int kSharedBytes = (BM * BK + BK * BN) * sizeof(float);
    static_assert(kSharedBytes <= 48 * 1024,
                  "configuration exceeds the conservative per-block shared-memory limit");

    __shared__ float tile_a[BM][BK];
    __shared__ float tile_b[BK][BN];

    // Step 1: preprocess the three thread mappings used by this kernel.
    //
    // Loading A/B: flatten the square compute layout into a linear thread id,
    // then remap it independently into the row-major shape of each operand tile.
    // Consecutive lanes therefore access consecutive columns whenever a tile row
    // is wide enough, enabling coalesced global-memory transactions.
    const int linear_thread = threadIdx.y * blockDim.x + threadIdx.x;
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    // Computing C: arrange the BlockSize total threads as a
    // kThreadExtent x kThreadExtent square. Each thread owns the contiguous
    // TM x TN output tile beginning at this position.
    const int thread_row = threadIdx.y * TM;
    const int thread_col = threadIdx.x * TN;

    float accumulators[TM][TN] = {};

    // Step 2: traverse K tiles, cooperatively load A/B, then compute a
    // BK x TM x TN register-tiled product for every thread.
    for (int tile_begin = 0; tile_begin < k; tile_begin += BK) {
        for (int a_index = linear_thread; a_index < BM * BK; a_index += kThreadCount) {
            const int a_load_row = a_index / BK;
            const int a_load_col = a_index % BK;
            const int global_row = block_row + a_load_row;
            const int global_col = tile_begin + a_load_col;
            tile_a[a_load_row][a_load_col] =
                (global_row < m && global_col < k) ? a[global_row * lda + global_col] : 0.0F;
        }
        for (int b_index = linear_thread; b_index < BK * BN; b_index += kThreadCount) {
            const int b_load_row = b_index / BN;
            const int b_load_col = b_index % BN;
            const int global_row = tile_begin + b_load_row;
            const int global_col = block_col + b_load_col;
            tile_b[b_load_row][b_load_col] =
                (global_row < k && global_col < n) ? b[global_row * ldb + global_col] : 0.0F;
        }
        __syncthreads();

        for (int inner = 0; inner < BK; ++inner) {
            for (int thread_m = 0; thread_m < TM; ++thread_m) {
                const float a_value = tile_a[thread_row + thread_m][inner];
                for (int thread_n = 0; thread_n < TN; ++thread_n) {
                    accumulators[thread_m][thread_n] +=
                        a_value * tile_b[inner][thread_col + thread_n];
                }
            }
        }
        __syncthreads();
    }

    // Step 3: write each thread's TM x TN accumulator tile back to C.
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
cudaError_t launch_v001_1_tiled(const GemmParams& params) {
    static_assert(BlockSize > 0 && BlockSize <= 1024,
                  "BlockSize must be a valid number of threads per block");
    constexpr int kThreadExtent = square_thread_extent(BlockSize);
    static_assert(kThreadExtent * kThreadExtent == BlockSize,
                  "the current compute mapping requires a square thread count");
    const dim3 block(kThreadExtent, kThreadExtent);
    const dim3 grid((params.n + BN - 1) / BN,
                    (params.m + BM - 1) / BM);
    gemm_v001_1_kernel<BM, BN, BK, BlockSize><<<grid, block, 0, params.stream>>>(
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

cudaError_t launch_v001_0(const GemmParams& params) {
    if (params.m <= 512 && params.n <= 512 && params.k <= 512) {
        return launch_v001_0_tiled<16>(params);
    }
    return launch_v001_0_tiled<32>(params);
}

cudaError_t launch_v001_0_tile8(const GemmParams& params) {
    return launch_v001_0_tiled<8>(params);
}

cudaError_t launch_v001_0_tile16(const GemmParams& params) {
    return launch_v001_0_tiled<16>(params);
}

cudaError_t launch_v001_0_tile32(const GemmParams& params) {
    return launch_v001_0_tiled<32>(params);
}

cudaError_t launch_v001_1(const GemmParams& params) {
    if (params.m <= 512 && params.n <= 512 && params.k <= 512) {
        return launch_v001_1_tiled<32, 32, 8, 256>(params);
    }
    return launch_v001_1_tiled<64, 64, 16, 256>(params);
}

cudaError_t launch_v001_1_bm32_bn32_bk8(const GemmParams& params) {
    return launch_v001_1_tiled<32, 32, 8, 256>(params);
}

cudaError_t launch_v001_1_bm32_bn32_bk32(const GemmParams& params) {
    return launch_v001_1_tiled<32, 32, 32, 1024>(params);
}

cudaError_t launch_v001_1_bm64_bn64_bk16(const GemmParams& params) {
    return launch_v001_1_tiled<64, 64, 16, 256>(params);
}

cudaError_t launch_v001_f_bm16_bn16_bk8_bs256(const GemmParams& params) {
    return launch_v001_1_tiled<16, 16, 8, 256>(params);
}

cudaError_t launch_v001_f_bm16_bn16_bk16_bs256(const GemmParams& params) {
    return launch_v001_1_tiled<16, 16, 16, 256>(params);
}

cudaError_t launch_v001_f_bm32_bn32_bk8_bs256(const GemmParams& params) {
    return launch_v001_1_tiled<32, 32, 8, 256>(params);
}

cudaError_t launch_v001_f_bm32_bn32_bk16_bs256(const GemmParams& params) {
    return launch_v001_1_tiled<32, 32, 16, 256>(params);
}

cudaError_t launch_v001_f_bm32_bn32_bk32_bs256(const GemmParams& params) {
    return launch_v001_1_tiled<32, 32, 32, 256>(params);
}

cudaError_t launch_v001_f_bm64_bn64_bk8_bs256(const GemmParams& params) {
    return launch_v001_1_tiled<64, 64, 8, 256>(params);
}

cudaError_t launch_v001_f_bm64_bn64_bk16_bs256(const GemmParams& params) {
    return launch_v001_1_tiled<64, 64, 16, 256>(params);
}

cudaError_t launch_v001_f_bm64_bn64_bk32_bs256(const GemmParams& params) {
    return launch_v001_1_tiled<64, 64, 32, 256>(params);
}

cudaError_t launch_v001_f_bm128_bn128_bk8_bs256(const GemmParams& params) {
    return launch_v001_1_tiled<128, 128, 8, 256>(params);
}

cudaError_t launch_v001_f_bm128_bn128_bk16_bs256(const GemmParams& params) {
    return launch_v001_1_tiled<128, 128, 16, 256>(params);
}

cudaError_t launch_v001_f_bm16_bn16_bk8_bs64(const GemmParams& params) {
    return launch_v001_1_tiled<16, 16, 8, 64>(params);
}

cudaError_t launch_v001_f_bm16_bn16_bk16_bs64(const GemmParams& params) {
    return launch_v001_1_tiled<16, 16, 16, 64>(params);
}

cudaError_t launch_v001_f_bm16_bn16_bk32_bs64(const GemmParams& params) {
    return launch_v001_1_tiled<16, 16, 32, 64>(params);
}

cudaError_t launch_v001_f_bm16_bn16_bk32_bs256(const GemmParams& params) {
    return launch_v001_1_tiled<16, 16, 32, 256>(params);
}

cudaError_t launch_v001_f_bm32_bn32_bk8_bs64(const GemmParams& params) {
    return launch_v001_1_tiled<32, 32, 8, 64>(params);
}

cudaError_t launch_v001_f_bm32_bn32_bk16_bs64(const GemmParams& params) {
    return launch_v001_1_tiled<32, 32, 16, 64>(params);
}

cudaError_t launch_v001_f_bm32_bn32_bk32_bs64(const GemmParams& params) {
    return launch_v001_1_tiled<32, 32, 32, 64>(params);
}

cudaError_t launch_v001_f_bm64_bn64_bk8_bs64(const GemmParams& params) {
    return launch_v001_1_tiled<64, 64, 8, 64>(params);
}

cudaError_t launch_v001_f_bm64_bn64_bk16_bs64(const GemmParams& params) {
    return launch_v001_1_tiled<64, 64, 16, 64>(params);
}

cudaError_t launch_v001_f_bm64_bn64_bk32_bs64(const GemmParams& params) {
    return launch_v001_1_tiled<64, 64, 32, 64>(params);
}

cudaError_t launch_v001_f_bm128_bn128_bk8_bs64(const GemmParams& params) {
    return launch_v001_1_tiled<128, 128, 8, 64>(params);
}

cudaError_t launch_v001_f_bm128_bn128_bk16_bs64(const GemmParams& params) {
    return launch_v001_1_tiled<128, 128, 16, 64>(params);
}

cudaError_t launch_v001_f_bm128_bn128_bk32_bs64(const GemmParams& params) {
    return launch_v001_1_tiled<128, 128, 32, 64>(params);
}

cudaError_t launch_v001_f_bm128_bn128_bk32_bs256(const GemmParams& params) {
    return launch_v001_1_tiled<128, 128, 32, 256>(params);
}

cudaError_t launch_v001_f_previous(const GemmParams& params) {
    if (params.m <= 320 && params.n <= 320 && params.k <= 320) {
        return launch_v001_1_tiled<16, 16, 16, 256>(params);
    }
    if (params.m <= 448 && params.n <= 448 && params.k <= 448) {
        return launch_v001_1_tiled<32, 32, 8, 256>(params);
    }
    if (params.m <= 1024 && params.n <= 1024 && params.k <= 1024) {
        return launch_v001_1_tiled<64, 64, 32, 256>(params);
    }
    return launch_v001_1_tiled<128, 64, 16, 256>(params);
}

cudaError_t launch_v001_f(const GemmParams& params) {
    if (params.m <= 320 && params.n <= 320 && params.k <= 320) {
        return launch_v001_1_tiled<16, 16, 16, 256>(params);
    }
    if (params.m <= 448 && params.n <= 448 && params.k <= 448) {
        return launch_v001_1_tiled<32, 32, 8, 256>(params);
    }
    if (params.m <= 1024 && params.n <= 1024 && params.k <= 1024) {
        return launch_v001_1_tiled<64, 64, 32, 256>(params);
    }
    return launch_v001_1_tiled<128, 128, 32, 256>(params);
}

}  // namespace gemm::v001_block_tiling
