# v000_naive 介绍

[内核源码](../../kernels/v000_naive/kernel.cu) · [复现命令](commands.md) · [版本实验](performance-summary.md) · [统一评测](../../results/README.md)

`v000_naive` 是项目的首个 FP32 GEMM 基线版本，面向 NVIDIA A100。

- 计算：`C = alpha * A * B + beta * C`
- 布局：row-major
- 实现：一个 CUDA 线程计算 `C` 的一个元素
- 线程块：`16 x 16`
- 优化：未使用 shared memory、tiling 或向量化

该版本主要用于验证项目的正确性与测试流程，并作为后续优化版本的性能基线。
