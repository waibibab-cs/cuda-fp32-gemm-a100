# v008_ncu_tuning 介绍

[内核源码](../../kernels/v008_ncu_tuning/kernel.cu) · [复现命令](commands.md) · [NCU 诊断](performance-summary.md) · [统一评测](../../results/README.md)

## v008.0：v007.F基线与NCU诊断

`v008_0` 与 `v007_F` 的计算和参数分发一致。独立目录及内核符号用于保存 40 个尺寸的
Nsight Compute 诊断基线，方便后续逐项复测。它沿用 v007.0 仅对 B 使用 `cp.async.cg`
的计算路径，保留 A 的转置、双缓冲、线程映射和写回布局。下表列出 v007.F 的五段分发。

| 方阵范围 | BM/BN/BK/BlockSize |
|---|---|
| `64–128` | `16/16/32/256` |
| `129–256` | `32/32/32/256` |
| `257–384` | `32/32/16/256` |
| `385–3840` | `64/64/16/256` |
| `>3840` | `128/128/16/256` |

本阶段在`benchmark/shapes/square_40.txt`的40组历史一致方阵上逐shape运行Nsight
Compute。每个进程只执行一次`v008_0`目标kernel，分别保存`.ncu-repz`与raw CSV，
采集Launch、Occupancy、SpeedOfLight、Compute/Memory Workload、Instruction、
Scheduler、Warp State和Source Counter等诊断信息。这样可以比较五个参数区间的资源
占用、计算/访存利用率、指令构成及warp stall来源，同时避免多个shape混入同一报告。

40组报告已经全部完成且无采集失败。压缩后的统一指标表由
`scripts/summarize_v008_0_ncu.py`生成到`results/raw/v008_0_ncu.csv`。当前结论是：
小矩阵首先受GPU并行度不足限制；全部参数区间都存在由A转置STS产生的Shared Memory
bank conflict；大矩阵已经接近FP32 FMA管线上限，DRAM带宽、寄存器spill和分支发散均
不是主要瓶颈。详细证据和下一阶段候选方向见`performance-summary.md`。
