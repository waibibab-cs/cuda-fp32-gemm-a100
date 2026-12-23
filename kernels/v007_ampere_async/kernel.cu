#include "kernels/v007_ampere_async/kernel.cuh"

#include <cstdint>

namespace gemm::v007_ampere_async {
namespace {

// 函数作用：根据线程块总线程数，求出“正方形逻辑线程布局”的边长
// constexpr：当输入是编译期常量时，这个函数可以在编译期间完成计算
// 例如代码中的constexpr int kThreadExtent=square_thread_extent(BlockSize);
// 在运行中不会真的计算，而是在编译时就确定
__host__ __device__ constexpr int square_thread_extent(int thread_count) {
    int extent = 1;
    while (extent * extent < thread_count) {
        ++extent;
    }
    return extent;
}

// 函数作用：检查16字节对齐，以安全使用float4访存
// forceinline：尽量在编译期将此函数进行内联
__device__ __forceinline__ bool is_aligned_16(const void* pointer) {
    return (reinterpret_cast<std::uintptr_t>(pointer) & 0xFU) == 0;
}

// Shared Memory地址转换
// 函数作用：将CUDA通用指针转换为32位Shared Memory地址，
// 供内联PTX的cp.async指令作为目标地址使用
// __cvta_generic_to_shared：将通用地址转换到Shared Memory地址空间
// static_cast<unsigned>：将结果转换成cp.async所需的32位地址，不会访问内存
__device__ __forceinline__ unsigned shared_address(const void* pointer) {
    return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}

// 使用cp.async异步复制16字节数据
// 函数作用：将Global Memory中的16字节数据直接异步复制到Shared Memory，
// 避免经过中间寄存器，复制完成需要配合commit_group和wait_group同步
// __CUDA_ARCH__ >= 800：仅在Ampere及以上架构生成cp.async指令
// .cg：绕过L1 Cache，通过L2 Cache访问Global Memory
// valid_bytes：源地址中的有效字节数；不足16字节时，其余目标字节自动填0
// %0、%1、%2分别对应Shared目标地址、Global源地址和有效字节数
__device__ __forceinline__ void cp_async_16(void* destination,
                                            const void* source,
                                            int valid_bytes) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::
                 "r"(shared_address(destination)), "l"(source), "r"(valid_bytes));
#endif
}

// 提交cp.async异步复制组
// 函数作用：将当前线程此前发出的、尚未提交的cp.async指令归入一个异步复制组
// commit_group只负责提交，不会等待复制完成，提交后线程可以继续执行计算
// 后续需要使用cp.async.wait_group等待该复制组完成
__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

// 等待所有已提交的cp.async复制组完成
// 函数作用：阻塞当前线程，直到当前线程提交的异步复制组全部完成
// wait_group 0中的0表示最多允许0个未完成的旧复制组，即等待全部完成
// 它只保证当前线程发出的cp.async完成；仍需配合__syncthreads()保证
// 整个线程块完成同步后，其他线程才能安全读取复制到Shared Memory的数据
__device__ __forceinline__ void cp_async_wait_group_0() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

// 负责让整个线程块协作，将一个完整、16字节对齐的B矩阵分块，
// 从Global Memory通过异步拷贝复制到Shared Memory
template <int BN, int BK, int BlockSize>
__device__ __forceinline__ void copy_aligned_b_tile_async(
    float* destination,
    const float* b,
    int ldb,
    int tile_begin,
    int block_col,
    int linear_thread) {
    // 需要搬运的float4向量数量
    constexpr int kVectorCount = BK * BN / 4;
    // 完整搬运轮次
    constexpr int kFullSlots = kVectorCount / BlockSize;
    // 最后一轮需要搬的向量个数
    constexpr int kRemainingVectors = kVectorCount % BlockSize;

    // 在编译期拆分完整块与可选尾块。在选定的 64×64×16、128×128×16 路径中，
    // 不存在循环控制或边界分支：每个线程分别发起 1 次或 2 次 16 字节拷贝。
    #pragma unroll
    // 搬完整的块
    for (int slot = 0; slot < kFullSlots; ++slot) {
        const int vector_index = linear_thread + slot * BlockSize;
        const int scalar_index = vector_index * 4;
        const int load_row = scalar_index / BN;
        const int load_col = scalar_index % BN;
        cp_async_16(&destination[scalar_index],
                    &b[(tile_begin + load_row) * ldb + block_col + load_col],
                    16);
    }
    // 处理最后一轮剩余的完整 float4，只有部分线程参与。
    if constexpr (kRemainingVectors != 0) {
        if (linear_thread < kRemainingVectors) {
            const int vector_index = linear_thread + kFullSlots * BlockSize;
            const int scalar_index = vector_index * 4;
            const int load_row = scalar_index / BN;
            const int load_col = scalar_index % BN;
            cp_async_16(&destination[scalar_index],
                        &b[(tile_begin + load_row) * ldb + block_col + load_col],
                        16);
        }
    }
}

// 该函数根据线程在warp中的N方向位置，将当前K步对应的TN个B元素
// 从Shared Memory的tile_b加载到线程私有寄存器fragment中，
// 并在条件允许时使用float4向量化读取。
template <int BN, int TN>
__device__ __forceinline__ void load_b_fragment(
    const float* tile_b,
    int inner,
    int warp_n,
    int lane_n,
    int thread_col,
    float (&fragment)[TN]) {
    // 一个warp在N方向排列8个逻辑线程
    constexpr int kWarpThreadN = 8;
    // 线程在N方向一次负责读取的float个数，取min(TN,4)
    constexpr int kNSubtile = TN >= 4 ? 4 : TN;

    // v004：TN 为 4 的倍数时使用 float4。
    if constexpr (TN % 4 == 0) {
        for (int thread_n = 0; thread_n < TN; thread_n += 4) {
            int col;
            if constexpr (TN == 8) {
                // v005.0：将线程原本连续负责的8列拆成两个分散的4列子块
                const int warp_col = warp_n * kWarpThreadN * TN;
                // v005.1:lane_n采用z-order映射
                col = warp_col + lane_n * 4 +
                // v005.0：确定当前是前半还是后半4列子块
                    (thread_n / 4) * kWarpThreadN * 4;
            } else {
                // TN=4 时只有一个子块，thread_col 已包含 Z-order 映射。
                col = thread_col + thread_n;
            }
            // 一次读取四个连续元素，分量供后续标量 FMA 使用。
            const float4 value =
                *reinterpret_cast<const float4*>(&tile_b[inner * BN + col]);
            fragment[thread_n + 0] = value.x;
            fragment[thread_n + 1] = value.y;
            fragment[thread_n + 2] = value.z;
            fragment[thread_n + 3] = value.w;
        }
    } else {
        // TN=1 或 2 时按标量读取。
        for (int thread_n = 0; thread_n < TN; ++thread_n) {
            // v005.1：thread_col包含Z-order线程映射
            const int col = thread_col +
            // v005.0：按照最多4列的分散子块计算组偏移
                (thread_n / kNSubtile) * kWarpThreadN * kNSubtile +
                thread_n % kNSubtile;
            fragment[thread_n] = tile_b[inner * BN + col];
        }
    }
}

// v007.0有意保留v006.1中A矩阵在Shared Memory内的转置布局。
// 这样可以维持原有的Shared Memory到寄存器的访问模式，
// 并确保v007.0只将B矩阵的Global Memory到Shared Memory路径改为cp.async。
template <int BM, int TM>
__device__ __forceinline__ void load_transposed_a_fragment(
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
            const float4 value = *reinterpret_cast<const float4*>(
                &tile_a[inner * BM + row]);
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

// 寄存器做外积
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
                            const int index = row * ldc + col + offset;
                            c[index] = alpha * accumulators[thread_m][thread_n + offset] +
                                beta * c[index];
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
                    const int index = row * ldc + col;
                    c[index] = alpha * accumulators[thread_m][thread_n] + beta * c[index];
                }
            }
        }
    }
}

// The current v007.0 is intentionally a minimal change from v006.1:
//   * A keeps LDG -> staged registers -> transposed STS.
//   * B alone uses aligned 16-byte cp.async into the alternate tile.
//   * The two Shared-Memory buffers and Shared -> register pipeline remain
//     equivalent in layout and scheduling to v006.1.
template <int BM, int BN, int BK, int BlockSize, bool FastAlignedB>
__global__ void gemm_v007_0_kernel(int m,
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
                  "float4 and cp.async paths require BK and BN divisible by four");

    constexpr int kWarpThreadM = 4;
    constexpr int kWarpThreadN = 8;
    constexpr int kWarpsN = kThreadExtent / kWarpThreadN;
    constexpr int TM = BM / kThreadExtent;
    constexpr int TN = BN / kThreadExtent;
    constexpr int kATileFloats = BM * BK;
    constexpr int kBTileFloats = BK * BN;
    constexpr int kTileFloats = kATileFloats + kBTileFloats;
    constexpr int kAVectorCount = kATileFloats / 4;
    constexpr int kBVectorCount = kBTileFloats / 4;
    constexpr int kAVectorsPerThread =
        (kAVectorCount + BlockSize - 1) / BlockSize;
    constexpr int kSharedBytes = 2 * kTileFloats * sizeof(float);
    static_assert(kWarpThreadM * kWarpThreadN == 32,
                  "the warp thread layout must contain 32 threads");
    static_assert(kThreadExtent % kWarpThreadM == 0 &&
                      kThreadExtent % kWarpThreadN == 0,
                  "the warp layout must divide the logical block layout");
    static_assert(kSharedBytes <= 96 * 1024,
                  "two-stage buffer exceeds the A100 per-block limit");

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

    // Bootstrap tile 0. A uses v006.1's register-assisted transpose, while B
    // already takes the new direct Global -> Shared asynchronous path.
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
    if constexpr (FastAlignedB) {
        copy_aligned_b_tile_async<BN, BK, BlockSize>(
            initial_b, b, ldb, 0, block_col, linear_thread);
    } else {
        for (int vector_index = linear_thread;
             vector_index < kBVectorCount;
             vector_index += BlockSize) {
            const int scalar_index = vector_index * 4;
            const int load_row = scalar_index / BN;
            const int load_col = scalar_index % BN;
            const int global_row = load_row;
            const int global_col = block_col + load_col;
            float* destination = &initial_b[load_row * BN + load_col];
            const float* source = global_row < k && global_col < n
                ? &b[global_row * ldb + global_col]
                : b;
            if (global_row < k && global_col + 3 < n &&
                is_aligned_16(source) && is_aligned_16(destination)) {
                cp_async_16(destination, source, 16);
            } else {
                #pragma unroll
                for (int offset = 0; offset < 4; ++offset) {
                    destination[offset] = global_row < k && global_col + offset < n
                        ? b[global_row * ldb + global_col + offset]
                        : 0.0F;
                }
            }
        }
    }
    cp_async_commit();
    cp_async_wait_group_0();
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

        if (has_next) {
            // A must remain register-staged because one contiguous Global
            // float4 is scattered across four rows of transposed Shared A.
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

            // B has identical contiguous Global and Shared layouts, so one
            // 16-byte copy replaces v006.1's staged_b register and later STS.
            if constexpr (FastAlignedB) {
                copy_aligned_b_tile_async<BN, BK, BlockSize>(
                    next_b,
                    b,
                    ldb,
                    tile_begin + BK,
                    block_col,
                    linear_thread);
            } else {
                for (int vector_index = linear_thread;
                     vector_index < kBVectorCount;
                     vector_index += BlockSize) {
                    const int scalar_index = vector_index * 4;
                    const int load_row = scalar_index / BN;
                    const int load_col = scalar_index % BN;
                    const int global_row = tile_begin + BK + load_row;
                    const int global_col = block_col + load_col;
                    float* destination = &next_b[load_row * BN + load_col];
                    const float* source = global_row < k && global_col < n
                        ? &b[global_row * ldb + global_col]
                        : b;
                    if (global_row < k && global_col + 3 < n &&
                        is_aligned_16(source) && is_aligned_16(destination)) {
                        cp_async_16(destination, source, 16);
                    } else {
                        #pragma unroll
                        for (int offset = 0; offset < 4; ++offset) {
                            destination[offset] =
                                global_row < k && global_col + offset < n
                                ? b[global_row * ldb + global_col + offset]
                                : 0.0F;
                        }
                    }
                }
            }
            cp_async_commit();
        }

        // Keep v006.1's Shared -> register two-fragment software pipeline.
        float a_fragment_0[TM];
        float b_fragment_0[TN];
        float a_fragment_1[TM];
        float b_fragment_1[TN];
        load_transposed_a_fragment<BM, TM>(
            current_a, 0, warp_m, lane_m, thread_row, a_fragment_0);
        load_b_fragment<BN, TN>(
            current_b, 0, warp_n, lane_n, thread_col, b_fragment_0);
        for (int inner = 0; inner < BK; inner += 2) {
            load_transposed_a_fragment<BM, TM>(
                current_a, inner + 1, warp_m, lane_m, thread_row, a_fragment_1);
            load_b_fragment<BN, TN>(
                current_b, inner + 1, warp_n, lane_n, thread_col, b_fragment_1);
            accumulate_fragment<TM, TN>(
                accumulators, a_fragment_0, b_fragment_0);
            if (inner + 2 < BK) {
                load_transposed_a_fragment<BM, TM>(
                    current_a, inner + 2, warp_m, lane_m, thread_row, a_fragment_0);
                load_b_fragment<BN, TN>(
                    current_b, inner + 2, warp_n, lane_n, thread_col, b_fragment_0);
            }
            accumulate_fragment<TM, TN>(
                accumulators, a_fragment_1, b_fragment_1);
        }

        if (has_next) {
            // Commit A after current-tile compute exactly as in v006.1. B has
            // been progressing asynchronously throughout that computation.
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
            cp_async_wait_group_0();
        }
        __syncthreads();
    }

    store_output<TM, TN>(m, n, alpha, beta, c, ldc,
                         block_row, block_col, thread_row, thread_col,
                         warp_m, warp_n, lane_m, lane_n, accumulators);
}

template <int BM, int BN, int BK, int BlockSize, bool FastAlignedB>
cudaError_t launch_v007_0_tiled_impl(const GemmParams& params) {
    constexpr int kSharedBytes =
        2 * (BM * BK + BK * BN) * sizeof(float);
    const cudaError_t attribute_status = cudaFuncSetAttribute(
        gemm_v007_0_kernel<BM, BN, BK, BlockSize, FastAlignedB>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSharedBytes);
    if (attribute_status != cudaSuccess) {
        return attribute_status;
    }
    const dim3 block(BlockSize);
    const dim3 grid((params.n + BN - 1) / BN,
                    (params.m + BM - 1) / BM);
    gemm_v007_0_kernel<BM, BN, BK, BlockSize, FastAlignedB>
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

template <int BM, int BN, int BK, int BlockSize>
cudaError_t launch_v007_0_tiled(const GemmParams& params) {
    const bool use_fast_aligned_b =
        (reinterpret_cast<std::uintptr_t>(params.b) & 0xFU) == 0 &&
        params.ldb % 4 == 0 && params.n % BN == 0 && params.k % BK == 0;
    if (use_fast_aligned_b) {
        return launch_v007_0_tiled_impl<BM, BN, BK, BlockSize, true>(params);
    }
    return launch_v007_0_tiled_impl<BM, BN, BK, BlockSize, false>(params);
}

}  // namespace

cudaError_t launch_v007_0_fixed_bm16_bn16_bk32_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<16, 16, 32, 256>(params);
}

cudaError_t launch_v007_0_fixed_bm32_bn32_bk32_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<32, 32, 32, 256>(params);
}

cudaError_t launch_v007_0_fixed_bm64_bn64_bk16_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<64, 64, 16, 256>(params);
}

cudaError_t launch_v007_0_fixed_bm128_bn128_bk16_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<128, 128, 16, 256>(params);
}

cudaError_t launch_v007_f_bm16_bn16_bk8_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<16, 16, 8, 256>(params);
}

cudaError_t launch_v007_f_bm16_bn16_bk16_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<16, 16, 16, 256>(params);
}

cudaError_t launch_v007_f_bm16_bn16_bk32_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<16, 16, 32, 256>(params);
}

cudaError_t launch_v007_f_bm32_bn32_bk8_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<32, 32, 8, 256>(params);
}

cudaError_t launch_v007_f_bm32_bn32_bk16_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<32, 32, 16, 256>(params);
}

cudaError_t launch_v007_f_bm32_bn32_bk32_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<32, 32, 32, 256>(params);
}

cudaError_t launch_v007_f_bm64_bn64_bk8_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<64, 64, 8, 256>(params);
}

cudaError_t launch_v007_f_bm64_bn64_bk16_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<64, 64, 16, 256>(params);
}

cudaError_t launch_v007_f_bm64_bn64_bk32_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<64, 64, 32, 256>(params);
}

cudaError_t launch_v007_f_bm128_bn128_bk8_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<128, 128, 8, 256>(params);
}

cudaError_t launch_v007_f_bm128_bn128_bk16_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<128, 128, 16, 256>(params);
}

cudaError_t launch_v007_f_bm128_bn128_bk32_bs256(const GemmParams& params) {
    return launch_v007_0_tiled<128, 128, 32, 256>(params);
}

cudaError_t launch_v007_0(const GemmParams& params) {
    if (params.m <= 128 && params.n <= 128 && params.k <= 128) {
        return launch_v007_0_fixed_bm16_bn16_bk32_bs256(params);
    }
    if (params.m <= 384 && params.n <= 384 && params.k <= 384) {
        return launch_v007_0_fixed_bm32_bn32_bk32_bs256(params);
    }
    if (params.m <= 3840 && params.n <= 3840 && params.k <= 3840) {
        return launch_v007_0_fixed_bm64_bn64_bk16_bs256(params);
    }
    return launch_v007_0_fixed_bm128_bn128_bk16_bs256(params);
}

cudaError_t launch_v007_f(const GemmParams& params) {
    if (params.m <= 128 && params.n <= 128 && params.k <= 128) {
        return launch_v007_f_bm16_bn16_bk32_bs256(params);
    }
    if (params.m <= 256 && params.n <= 256 && params.k <= 256) {
        return launch_v007_f_bm32_bn32_bk32_bs256(params);
    }
    if (params.m <= 384 && params.n <= 384 && params.k <= 384) {
        return launch_v007_f_bm32_bn32_bk16_bs256(params);
    }
    if (params.m <= 3840 && params.n <= 3840 && params.k <= 3840) {
        return launch_v007_f_bm64_bn64_bk16_bs256(params);
    }
    return launch_v007_f_bm128_bn128_bk16_bs256(params);
}

}  // namespace gemm::v007_ampere_async
