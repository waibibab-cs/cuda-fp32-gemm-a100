# v000_naive

最简单的 FP32 GEMM 基线：一个 CUDA 线程计算 `C` 的一个元素。

- 计算：`C = alpha * A * B + beta * C`
- 布局：row-major
- block：`16 x 16`
- grid：覆盖整个 `M x N` 输出矩阵
- 优化：无 shared memory、无 tiling、无向量化
- 边界：支持不能被 block 尺寸整除的 `M` 和 `N`

该版本用于验证统一接口、正确性测试和 benchmark 流程，并作为后续版本的性能基线。
