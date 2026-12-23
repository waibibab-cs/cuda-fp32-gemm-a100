# v008_ncu_tuning

`v008_0` 是与 [v007_F](../v007_ampere_async/kernel.cu) 等价的 Nsight Compute
诊断基线。它保留 B 的 `cp.async.cg` 路径和五段分发，独立的内核符号方便过滤采样、
归档 40 组方阵的分析结果，并为后续实验保留对照。演进总表只计一次计算实现。

[指标表](../../results/raw/v008_0_ncu.csv) · [分析与后续方向](../../docs/v008_ncu_tuning/performance-summary.md)
