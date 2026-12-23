# v006_double_buffer 介绍

[内核源码](../../kernels/v006_double_buffer/kernel.cu) · [复现命令](commands.md) · [版本实验](performance-summary.md) · [统一评测](../../results/README.md)

## v006.0：Shared Memory→Register 双缓冲

v006.0 在 v005.F 上只修改 `BK` 内循环的 Shared Memory→Register 搬运顺序。
内核使用两套具名的 A/B register fragment：计算当前 K 切片前先读取下一切片，随后
两套fragment交替使用，使相互独立的LDS与FMA指令有机会被硬件流水调度。

实现按两个K步为一组：`fragment_0` 已保存当前偶数步，先将下一奇数步读入
`fragment_1`，再用 `fragment_0` 计算；随后预取下一偶数步并用 `fragment_1` 计算。
使用具名数组而不是运行时索引的 `fragment[2]`，避免动态索引迫使fragment落入local
memory。

本版本没有加入 Global Memory→Shared Memory 双缓冲、`cp.async`、循环展开、参数搜索
或其他优化；v005.F的Z-order线程映射、分散4×4子块、共享内存布局和float4路径均保持
不变。

## 继承的 v005.F 参数

| 方阵尺寸范围 | BM/BN/BK/BlockSize | TM/TN |
|---|---:|---:|
| `≤128` | `16/16/32/256` | `1/1` |
| `129–512` | `32/32/32/256` | `2/2` |
| `513–4864` | `64/64/16/256` | `4/4` |
| `>4864` | `128/128/32/256` | `8/8` |

默认启动入口为 `v006_0`。四个 `v006_0_fixed_*` 入口与上表逐项对应，仅用于直接验证
每个实际模板实例的正确性，不是额外的性能版本。本次按非F版本规则测试
`square_large_30.txt` 中30组 `M=N=K>=1280` 大方阵。

## v006.1：Global Memory→Shared Memory 双缓冲

v006.1完整保留v006.0的Shared Memory→Register双缓冲，并增加两套shared tile。
第0个K tile先同步装入shared memory；之后每轮先把下一个K tile通过float4从Global
Memory预取到每线程的暂存寄存器，再计算当前shared tile，最后把暂存数据写入另一套
shared buffer并同步。下一轮交换两套buffer，从而让下一tile的LDG延迟与当前tile的
LDS/FMA计算形成重叠窗口，同时不会覆盖仍在读取的数据。

本版本没有使用 `cp.async`，也没有增加参数搜索、修改线程映射或改变计算结果布局。
为保持向量化暂存数组位于寄存器，固定次数的装载/提交小循环使用编译期展开；该展开
属于Global→Shared双缓冲的实现组成，不作用于BK计算循环。

v006.1继续使用上表完全相同的四段分发，并提供四个一一对应的
`v006_1_fixed_*` 正确性入口。双shared buffer的占用分别为8、16、16、64 KiB；最大
配置超过默认48 KiB/block，因此启动器使用动态shared memory并通过
`cudaFuncSetAttribute`申请64 KiB。

## v006.F：12组参数搜索

v006.F保持v006.1代码不变，在历史F版本共用的 `square_40.txt` 上搜索
`BM=BN∈{16,32,64,128}`、`BK∈{8,16,32}`、`BlockSize=256` 的12组组合。连续分段
优化得到以下四段最终分发：

| 方阵尺寸范围 | BM/BN/BK/BlockSize |
|---|---:|
| `≤128` | `16/16/32/256` |
| `129–384` | `32/32/32/256` |
| `385–3840` | `64/64/16/256` |
| `>3840` | `128/128/16/256` |

筛选数据上四段策略预测cuBLAS占比为90.54%，逐shape最优上限为90.63%；增加到五段
只提高0.05个百分点，因此保留四段策略。
