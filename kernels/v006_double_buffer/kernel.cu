#include "kernels/v006_double_buffer/kernel.cuh"

#include <cstdint>

namespace gemm::v006_double_buffer {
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

template <int BM, int BK, int TM>
__device__ __forceinline__ void load_a_fragment(
    const float (&tile_a)[BK][BM],
    int inner,
    int warp_m,
    int lane_m,
    int thread_row,
    float (&fragment)[TM]) {
    constexpr int kWarpThreadM = 4;
    constexpr int kMSubtile = TM >= 4 ? 4 : TM;
    if constexpr (TM % 4 == 0) {
        for (int thread_m = 0; thread_m < TM; thread_m += 4) {
            int row;
            if constexpr (TM == 8) {
                const int warp_row = warp_m * kWarpThreadM * TM;
                row = warp_row + lane_m * 4 +
                    (thread_m / 4) * kWarpThreadM * 4;
            } else {
                row = thread_row + thread_m;
            }
            const float4 value =
                *reinterpret_cast<const float4*>(&tile_a[inner][row]);
            fragment[thread_m + 0] = value.x;
            fragment[thread_m + 1] = value.y;
            fragment[thread_m + 2] = value.z;
            fragment[thread_m + 3] = value.w;
        }
    } else {
        for (int thread_m = 0; thread_m < TM; ++thread_m) {
            const int row = thread_row +
                (thread_m / kMSubtile) * kWarpThreadM * kMSubtile +
                thread_m % kMSubtile;
            fragment[thread_m] = tile_a[inner][row];
        }
    }
}

template <int BN, int BK, int TN>
__device__ __forceinline__ void load_b_fragment(
    const float (&tile_b)[BK][BN],
    int inner,
    int warp_n,
    int lane_n,
    int thread_col,
    float (&fragment)[TN]) {
    constexpr int kWarpThreadN = 8;
    constexpr int kNSubtile = TN >= 4 ? 4 : TN;
    if constexpr (TN % 4 == 0) {
        for (int thread_n = 0; thread_n < TN; thread_n += 4) {
            int col;
            if constexpr (TN == 8) {
                const int warp_col = warp_n * kWarpThreadN * TN;
                col = warp_col + lane_n * 4 +
                    (thread_n / 4) * kWarpThreadN * 4;
            } else {
                col = thread_col + thread_n;
            }
            const float4 value =
                *reinterpret_cast<const float4*>(&tile_b[inner][col]);
            fragment[thread_n + 0] = value.x;
            fragment[thread_n + 1] = value.y;
            fragment[thread_n + 2] = value.z;
            fragment[thread_n + 3] = value.w;
        }
    } else {
        for (int thread_n = 0; thread_n < TN; ++thread_n) {
            const int col = thread_col +
                (thread_n / kNSubtile) * kWarpThreadN * kNSubtile +
                thread_n % kNSubtile;
            fragment[thread_n] = tile_b[inner][col];
        }
    }
}

template <int TM, int TN>
__device__ __forceinline__ void accumulate_fragment(
    float (&accumulators)[TM][TN],
    const float (&a_fragment)[TM],
    const float (&b_fragment)[TN]) {
    for (int thread_m = 0; thread_m < TM; ++thread_m) {
        for (int thread_n = 0; thread_n < TN; ++thread_n) {
            accumulators[thread_m][thread_n] +=
                a_fragment[thread_m] * b_fragment[thread_n];
        }
    }
}

template <int BM, int TM>
__device__ __forceinline__ void load_a_fragment_flat(
    const float* tile_a,
    int inner,
    int warp_m,
    int lane_m,
    int thread_row,
    float (&fragment)[TM]) {
    constexpr int kWarpThreadM = 4;
    constexpr int kMSubtile = TM >= 4 ? 4 : TM;
    if constexpr (TM % 4 == 0) {
        for (int thread_m = 0; thread_m < TM; thread_m += 4) {
            int row;
            if constexpr (TM == 8) {
                const int warp_row = warp_m * kWarpThreadM * TM;
                row = warp_row + lane_m * 4 +
                    (thread_m / 4) * kWarpThreadM * 4;
            } else {
                row = thread_row + thread_m;
            }
            const float4 value =
                *reinterpret_cast<const float4*>(&tile_a[inner * BM + row]);
            fragment[thread_m + 0] = value.x;
            fragment[thread_m + 1] = value.y;
            fragment[thread_m + 2] = value.z;
            fragment[thread_m + 3] = value.w;
        }
    } else {
        for (int thread_m = 0; thread_m < TM; ++thread_m) {
            const int row = thread_row +
                (thread_m / kMSubtile) * kWarpThreadM * kMSubtile +
                thread_m % kMSubtile;
            fragment[thread_m] = tile_a[inner * BM + row];
        }
    }
}

template <int BN, int TN>
__device__ __forceinline__ void load_b_fragment_flat(
    const float* tile_b,
    int inner,
    int warp_n,
    int lane_n,
    int thread_col,
    float (&fragment)[TN]) {
    constexpr int kWarpThreadN = 8;
    constexpr int kNSubtile = TN >= 4 ? 4 : TN;
    if constexpr (TN % 4 == 0) {
        for (int thread_n = 0; thread_n < TN; thread_n += 4) {
            int col;
            if constexpr (TN == 8) {
                const int warp_col = warp_n * kWarpThreadN * TN;
                col = warp_col + lane_n * 4 +
                    (thread_n / 4) * kWarpThreadN * 4;
            } else {
                col = thread_col + thread_n;
            }
            const float4 value =
                *reinterpret_cast<const float4*>(&tile_b[inner * BN + col]);
            fragment[thread_n + 0] = value.x;
            fragment[thread_n + 1] = value.y;
            fragment[thread_n + 2] = value.z;
            fragment[thread_n + 3] = value.w;
        }
    } else {
        for (int thread_n = 0; thread_n < TN; ++thread_n) {
            const int col = thread_col +
                (thread_n / kNSubtile) * kWarpThreadN * kNSubtile +
                thread_n % kNSubtile;
            fragment[thread_n] = tile_b[inner * BN + col];
        }
    }
}

template <int TM, int TN>
__device__ __forceinline__ void store_output(
    int m,
    int n,
    float alpha,
    float beta,
    float* c,
    int ldc,
    int block_row,
    int block_col,
    int thread_row,
    int thread_col,
    int warp_m,
    int warp_n,
    int lane_m,
    int lane_n,
    const float (&accumulators)[TM][TN]) {
    constexpr int kWarpThreadM = 4;
    constexpr int kWarpThreadN = 8;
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
            const int row = block_row + thread_row + thread_m;
            for (int thread_n = 0; thread_n < TN; ++thread_n) {
                const int col = block_col + thread_col + thread_n;
                if (row < m && col < n) {
                    const int output_index = row * ldc + col;
                    c[output_index] =
                        alpha * accumulators[thread_m][thread_n] +
                        beta * c[output_index];
                }
            }
        }
    }
}

// v006.0 keeps the complete v005.F data layout and launch configuration. Its
// only change is a two-stage Shared Memory -> register software pipeline.
template <int BM, int BN, int BK, int BlockSize>
__global__ void gemm_v006_0_kernel(int m,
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
    static_assert(BK % 4 == 0 && BK % 2 == 0 && BN % 4 == 0,
                  "vector loading and the two-stage pipeline require an even BK divisible by four");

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

    __shared__ __align__(16) float tile_a[BK][BM];
    __shared__ __align__(16) float tile_b[BK][BN];

    const int linear_thread = threadIdx.x;
    const int warp_id = linear_thread / 32;
    const int lane_id = linear_thread % 32;
    const int warp_m = warp_id / kWarpsN;
    const int warp_n = warp_id % kWarpsN;
    const int lane_m = lane_id % 2 + (lane_id / 16) * 2;
    const int lane_n = (lane_id % 16) / 2;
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

        float a_fragment_0[TM];
        float b_fragment_0[TN];
        float a_fragment_1[TM];
        float b_fragment_1[TN];

        load_a_fragment<BM, BK, TM>(
            tile_a, 0, warp_m, lane_m, thread_row, a_fragment_0);
        load_b_fragment<BN, BK, TN>(
            tile_b, 0, warp_n, lane_n, thread_col, b_fragment_0);

        // Two explicitly named buffers avoid dynamic register-array indexing.
        // Loading the next K slice before consuming the current slice exposes
        // independent LDS and FMA instructions to the warp scheduler.
        for (int inner = 0; inner < BK; inner += 2) {
            load_a_fragment<BM, BK, TM>(
                tile_a, inner + 1, warp_m, lane_m, thread_row, a_fragment_1);
            load_b_fragment<BN, BK, TN>(
                tile_b, inner + 1, warp_n, lane_n, thread_col, b_fragment_1);
            accumulate_fragment<TM, TN>(accumulators, a_fragment_0, b_fragment_0);

            if (inner + 2 < BK) {
                load_a_fragment<BM, BK, TM>(
                    tile_a, inner + 2, warp_m, lane_m, thread_row, a_fragment_0);
                load_b_fragment<BN, BK, TN>(
                    tile_b, inner + 2, warp_n, lane_n, thread_col, b_fragment_0);
            }
            accumulate_fragment<TM, TN>(accumulators, a_fragment_1, b_fragment_1);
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
            const int row = block_row + thread_row + thread_m;
            for (int thread_n = 0; thread_n < TN; ++thread_n) {
                const int col = block_col + thread_col + thread_n;
                if (row < m && col < n) {
                    const int output_index = row * ldc + col;
                    c[output_index] =
                        alpha * accumulators[thread_m][thread_n] +
                        beta * c[output_index];
                }
            }
        }
    }
}

// v006.1 adds a two-stage Global Memory -> Shared Memory pipeline to v006.0.
// The next global tile is first issued into per-thread registers, while the
// current shared tile is consumed. It is committed to the alternate shared
// buffer only after the current tile has finished.
template <int BM, int BN, int BK, int BlockSize>
__global__ void gemm_v006_1_kernel(int m,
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
    static_assert(BK % 4 == 0 && BK % 2 == 0 && BN % 4 == 0,
                  "vector loading and register pipelining require BK divisible by four");

    constexpr int kWarpThreadM = 4;
    constexpr int kWarpThreadN = 8;
    constexpr int kWarpsN = kThreadExtent / kWarpThreadN;
    constexpr int TM = BM / kThreadExtent;
    constexpr int TN = BN / kThreadExtent;
    constexpr int kAVectorCount = BM * BK / 4;
    constexpr int kBVectorCount = BK * BN / 4;
    constexpr int kAVectorsPerThread =
        (kAVectorCount + BlockSize - 1) / BlockSize;
    constexpr int kBVectorsPerThread =
        (kBVectorCount + BlockSize - 1) / BlockSize;
    constexpr int kATileFloats = BM * BK;
    constexpr int kBTileFloats = BK * BN;
    constexpr int kTileFloats = kATileFloats + kBTileFloats;
    constexpr int kDoubleBufferBytes = 2 * kTileFloats * sizeof(float);
    static_assert(kWarpThreadM * kWarpThreadN == 32,
                  "the warp thread layout must contain 32 threads");
    static_assert(kThreadExtent % kWarpThreadM == 0 &&
                      kThreadExtent % kWarpThreadN == 0,
                  "the warp layout must divide the logical block layout");
    static_assert(kDoubleBufferBytes <= 96 * 1024,
                  "double-buffered shared-memory allocation is unexpectedly large");

    extern __shared__ __align__(16) float shared_memory[];

    const int linear_thread = threadIdx.x;
    const int warp_id = linear_thread / 32;
    const int lane_id = linear_thread % 32;
    const int warp_m = warp_id / kWarpsN;
    const int warp_n = warp_id % kWarpsN;
    const int lane_m = lane_id % 2 + (lane_id / 16) * 2;
    const int lane_n = (lane_id % 16) / 2;
    const int logical_thread_m = warp_m * kWarpThreadM + lane_m;
    const int logical_thread_n = warp_n * kWarpThreadN + lane_n;
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int thread_row = logical_thread_m * TM;
    const int thread_col = logical_thread_n * TN;

    float accumulators[TM][TN] = {};

    // Bootstrap buffer 0 synchronously. Later tiles are prefetched into
    // registers and committed to the alternate shared buffer.
    float* initial_a = shared_memory;
    float* initial_b = initial_a + kATileFloats;
    for (int vector_index = linear_thread;
         vector_index < kAVectorCount;
         vector_index += BlockSize) {
        const int scalar_index = vector_index * 4;
        const int load_row = scalar_index / BK;
        const int load_col = scalar_index % BK;
        const int global_row = block_row + load_row;
        const int global_col = load_col;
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
        initial_a[(load_col + 0) * BM + load_row] = value.x;
        initial_a[(load_col + 1) * BM + load_row] = value.y;
        initial_a[(load_col + 2) * BM + load_row] = value.z;
        initial_a[(load_col + 3) * BM + load_row] = value.w;
    }
    for (int vector_index = linear_thread;
         vector_index < kBVectorCount;
         vector_index += BlockSize) {
        const int scalar_index = vector_index * 4;
        const int load_row = scalar_index / BN;
        const int load_col = scalar_index % BN;
        const int global_row = load_row;
        const int global_col = block_col + load_col;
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
        *reinterpret_cast<float4*>(&initial_b[load_row * BN + load_col]) = value;
    }
    __syncthreads();

    for (int tile_begin = 0, tile_index = 0;
         tile_begin < k;
         tile_begin += BK, ++tile_index) {
        const int current_buffer = tile_index & 1;
        const int next_buffer = current_buffer ^ 1;
        float* current_a = shared_memory + current_buffer * kTileFloats;
        float* current_b = current_a + kATileFloats;
        float* next_a = shared_memory + next_buffer * kTileFloats;
        float* next_b = next_a + kATileFloats;
        const bool has_next = tile_begin + BK < k;

        float4 staged_a[kAVectorsPerThread];
        float4 staged_b[kBVectorsPerThread];

        // Issue next-tile global loads before consuming the current shared tile.
        if (has_next) {
            #pragma unroll
            for (int slot = 0; slot < kAVectorsPerThread; ++slot) {
                const int vector_index = linear_thread + slot * BlockSize;
                if (vector_index < kAVectorCount) {
                    const int scalar_index = vector_index * 4;
                    const int load_row = scalar_index / BK;
                    const int load_col = scalar_index % BK;
                    const int global_row = block_row + load_row;
                    const int global_col = tile_begin + BK + load_col;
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
                    staged_a[slot] = value;
                }
            }
            #pragma unroll
            for (int slot = 0; slot < kBVectorsPerThread; ++slot) {
                const int vector_index = linear_thread + slot * BlockSize;
                if (vector_index < kBVectorCount) {
                    const int scalar_index = vector_index * 4;
                    const int load_row = scalar_index / BN;
                    const int load_col = scalar_index % BN;
                    const int global_row = tile_begin + BK + load_row;
                    const int global_col = block_col + load_col;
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
                    staged_b[slot] = value;
                }
            }
        }

        // Keep the v006.0 Shared -> register two-stage pipeline unchanged.
        float a_fragment_0[TM];
        float b_fragment_0[TN];
        float a_fragment_1[TM];
        float b_fragment_1[TN];
        load_a_fragment_flat<BM, TM>(
            current_a, 0, warp_m, lane_m, thread_row, a_fragment_0);
        load_b_fragment_flat<BN, TN>(
            current_b, 0, warp_n, lane_n, thread_col, b_fragment_0);
        for (int inner = 0; inner < BK; inner += 2) {
            load_a_fragment_flat<BM, TM>(
                current_a, inner + 1, warp_m, lane_m, thread_row, a_fragment_1);
            load_b_fragment_flat<BN, TN>(
                current_b, inner + 1, warp_n, lane_n, thread_col, b_fragment_1);
            accumulate_fragment<TM, TN>(accumulators, a_fragment_0, b_fragment_0);
            if (inner + 2 < BK) {
                load_a_fragment_flat<BM, TM>(
                    current_a, inner + 2, warp_m, lane_m, thread_row, a_fragment_0);
                load_b_fragment_flat<BN, TN>(
                    current_b, inner + 2, warp_n, lane_n, thread_col, b_fragment_0);
            }
            accumulate_fragment<TM, TN>(accumulators, a_fragment_1, b_fragment_1);
        }

        if (has_next) {
            #pragma unroll
            for (int slot = 0; slot < kAVectorsPerThread; ++slot) {
                const int vector_index = linear_thread + slot * BlockSize;
                if (vector_index < kAVectorCount) {
                    const int scalar_index = vector_index * 4;
                    const int load_row = scalar_index / BK;
                    const int load_col = scalar_index % BK;
                    const float4 value = staged_a[slot];
                    next_a[(load_col + 0) * BM + load_row] = value.x;
                    next_a[(load_col + 1) * BM + load_row] = value.y;
                    next_a[(load_col + 2) * BM + load_row] = value.z;
                    next_a[(load_col + 3) * BM + load_row] = value.w;
                }
            }
            #pragma unroll
            for (int slot = 0; slot < kBVectorsPerThread; ++slot) {
                const int vector_index = linear_thread + slot * BlockSize;
                if (vector_index < kBVectorCount) {
                    const int scalar_index = vector_index * 4;
                    const int load_row = scalar_index / BN;
                    const int load_col = scalar_index % BN;
                    *reinterpret_cast<float4*>(&next_b[load_row * BN + load_col]) =
                        staged_b[slot];
                }
            }
        }
        __syncthreads();
    }

    store_output<TM, TN>(m,
                         n,
                         alpha,
                         beta,
                         c,
                         ldc,
                         block_row,
                         block_col,
                         thread_row,
                         thread_col,
                         warp_m,
                         warp_n,
                         lane_m,
                         lane_n,
                         accumulators);
}

template <int BM, int BN, int BK, int BlockSize>
cudaError_t launch_v006_0_tiled(const GemmParams& params) {
    const dim3 block(BlockSize);
    const dim3 grid((params.n + BN - 1) / BN,
                    (params.m + BM - 1) / BM);
    gemm_v006_0_kernel<BM, BN, BK, BlockSize><<<grid, block, 0, params.stream>>>(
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

template <int BM, int BN, int BK, int BlockSize>
cudaError_t launch_v006_1_tiled(const GemmParams& params) {
    constexpr int kSharedBytes =
        2 * (BM * BK + BK * BN) * sizeof(float);
    const cudaError_t attribute_status = cudaFuncSetAttribute(
        gemm_v006_1_kernel<BM, BN, BK, BlockSize>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSharedBytes);
    if (attribute_status != cudaSuccess) {
        return attribute_status;
    }
    const dim3 block(BlockSize);
    const dim3 grid((params.n + BN - 1) / BN,
                    (params.m + BM - 1) / BM);
    gemm_v006_1_kernel<BM, BN, BK, BlockSize>
        <<<grid, block, kSharedBytes, params.stream>>>(params.m,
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

cudaError_t launch_v006_0_fixed_bm16_bn16_bk32_bs256(const GemmParams& params) {
    return launch_v006_0_tiled<16, 16, 32, 256>(params);
}

cudaError_t launch_v006_0_fixed_bm32_bn32_bk32_bs256(const GemmParams& params) {
    return launch_v006_0_tiled<32, 32, 32, 256>(params);
}

cudaError_t launch_v006_0_fixed_bm64_bn64_bk16_bs256(const GemmParams& params) {
    return launch_v006_0_tiled<64, 64, 16, 256>(params);
}

cudaError_t launch_v006_0_fixed_bm128_bn128_bk32_bs256(const GemmParams& params) {
    return launch_v006_0_tiled<128, 128, 32, 256>(params);
}

cudaError_t launch_v006_0(const GemmParams& params) {
    if (params.m <= 128 && params.n <= 128 && params.k <= 128) {
        return launch_v006_0_fixed_bm16_bn16_bk32_bs256(params);
    }
    if (params.m <= 512 && params.n <= 512 && params.k <= 512) {
        return launch_v006_0_fixed_bm32_bn32_bk32_bs256(params);
    }
    if (params.m <= 4864 && params.n <= 4864 && params.k <= 4864) {
        return launch_v006_0_fixed_bm64_bn64_bk16_bs256(params);
    }
    return launch_v006_0_fixed_bm128_bn128_bk32_bs256(params);
}

cudaError_t launch_v006_1_fixed_bm16_bn16_bk32_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<16, 16, 32, 256>(params);
}

cudaError_t launch_v006_1_fixed_bm32_bn32_bk32_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<32, 32, 32, 256>(params);
}

cudaError_t launch_v006_1_fixed_bm64_bn64_bk16_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<64, 64, 16, 256>(params);
}

cudaError_t launch_v006_1_fixed_bm128_bn128_bk32_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<128, 128, 32, 256>(params);
}

cudaError_t launch_v006_1(const GemmParams& params) {
    if (params.m <= 128 && params.n <= 128 && params.k <= 128) {
        return launch_v006_1_fixed_bm16_bn16_bk32_bs256(params);
    }
    if (params.m <= 512 && params.n <= 512 && params.k <= 512) {
        return launch_v006_1_fixed_bm32_bn32_bk32_bs256(params);
    }
    if (params.m <= 4864 && params.n <= 4864 && params.k <= 4864) {
        return launch_v006_1_fixed_bm64_bn64_bk16_bs256(params);
    }
    return launch_v006_1_fixed_bm128_bn128_bk32_bs256(params);
}

cudaError_t launch_v006_f_bm16_bn16_bk8_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<16, 16, 8, 256>(params);
}
cudaError_t launch_v006_f_bm16_bn16_bk16_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<16, 16, 16, 256>(params);
}
cudaError_t launch_v006_f_bm16_bn16_bk32_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<16, 16, 32, 256>(params);
}
cudaError_t launch_v006_f_bm32_bn32_bk8_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<32, 32, 8, 256>(params);
}
cudaError_t launch_v006_f_bm32_bn32_bk16_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<32, 32, 16, 256>(params);
}
cudaError_t launch_v006_f_bm32_bn32_bk32_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<32, 32, 32, 256>(params);
}
cudaError_t launch_v006_f_bm64_bn64_bk8_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<64, 64, 8, 256>(params);
}
cudaError_t launch_v006_f_bm64_bn64_bk16_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<64, 64, 16, 256>(params);
}
cudaError_t launch_v006_f_bm64_bn64_bk32_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<64, 64, 32, 256>(params);
}
cudaError_t launch_v006_f_bm128_bn128_bk8_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<128, 128, 8, 256>(params);
}
cudaError_t launch_v006_f_bm128_bn128_bk16_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<128, 128, 16, 256>(params);
}
cudaError_t launch_v006_f_bm128_bn128_bk32_bs256(const GemmParams& params) {
    return launch_v006_1_tiled<128, 128, 32, 256>(params);
}

cudaError_t launch_v006_f(const GemmParams& params) {
    if (params.m <= 128 && params.n <= 128 && params.k <= 128) {
        return launch_v006_f_bm16_bn16_bk32_bs256(params);
    }
    if (params.m <= 384 && params.n <= 384 && params.k <= 384) {
        return launch_v006_f_bm32_bn32_bk32_bs256(params);
    }
    if (params.m <= 3840 && params.n <= 3840 && params.k <= 3840) {
        return launch_v006_f_bm64_bn64_bk16_bs256(params);
    }
    return launch_v006_f_bm128_bn128_bk16_bs256(params);
}

}  // namespace gemm::v006_double_buffer
