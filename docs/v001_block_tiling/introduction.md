# v001_block_tiling 介绍

[内核源码](../../kernels/v001_block_tiling/kernel.cu) · [复现命令](commands.md) · [版本实验](performance-summary.md) · [统一评测](../../results/README.md)

该系列在 v000 基础上引入 block-level tiling。所有 `v001_x` 算子统一写在
`kernels/v001_block_tiling/kernel.cu` 中，对应说明也统一维护在本目录的三个文档中。

| 版本 | 主要变化 |
|---|---|
| `v001_0` | 使用 shared memory 实现基础分块；小矩阵 tile 16，大矩阵 tile 32 |
| `v001_1` | 由输出分块和线程块总线程数推导 TM/TN，并为 A、B 加载进行线程重排 |
| `v001_F` | 在 40 个方阵尺寸上筛选 BM/BN/BK/BlockSize，并用阈值分发综合最优配置 |

v001_0 比较了 tile 8、16、32。对应线程数为 64、256、1024，shared memory 用量为
512 B、2 KiB、8 KiB，均在 A100 限制内。当前默认策略是三个矩阵维度均不超过 512
时使用 tile 16，否则使用 tile 32。

v001_1 的模板只传入 `BM/BN/BK/BlockSize`，其中 `BlockSize` 表示一个线程块的
**总线程数**。当前计算映射在内核中将这些线程排成方形，并自动推导：

```text
ThreadExtent = sqrt(BlockSize)
blockDim = (ThreadExtent, ThreadExtent)
TM = BM / ThreadExtent
TN = BN / ThreadExtent
```

当前比较三组配置：`32/32/32 + BlockSize 1024`、`32/32/8 + BlockSize 256`、
`64/64/16 + BlockSize 256`。它们在当前实现中分别推导出 `32x32`、`16x16`、
`16x16` 的二维线程布局。第一组包含 v001_0 的大矩阵分块参数；后两组分别由每个线程
计算 `2 x 2` 和 `4 x 4` 个输出。

每轮 K-Loop 中，代码先将线性线程号分别重排为 A tile 和 B tile 的二维加载坐标，
让同一 warp 尽量访问连续列；随后执行 `BK-TM-TN` 三层计算循环，最后写回线程负责的
`TM x TN` 结果子矩阵。

v001.F 基于 v001.1 的 kernel 结构，使用 64–8192 的 40 个方阵尺寸筛选以下 24 组参数：

| BM=BN | BK | BlockSize |
|---|---|---|
| 16、32、64、128 | 8、16、32 | 64、256 |

其中 `M=N=K>=1280` 定义为大矩阵，在 40 个测试尺寸中占 30 组，即 75%。
修改前的四段 `v001_F_previous` 仅作为同条件比较基线，不计入上述 24 组搜索参数。

筛选阶段统一执行 2 次 warmup 和 5 次正式迭代；最终阈值分发策略使用 5 次 warmup、
20 次正式迭代重新测试，并与同场 v001.1、v000 和 cuBLAS 比较。

筛选后采用四段默认策略：

| 方阵尺寸范围 | BM/BN/BK/BlockSize |
|---|---|
| ≤320 | `16/16/16/256` |
| 321–448 | `32/32/8/256` |
| 449–1024 | `64/64/32/256` |
| >1024 | `128/128/32/256` |

启动函数以三个维度均不超过 320、448、1024 作为阈值；超过 1024 时使用最后一组配置。
