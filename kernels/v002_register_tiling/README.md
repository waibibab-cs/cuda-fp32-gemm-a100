# v002_register_tiling

`v002_0` 在 v001.F 基础上只增加线程级 A/B 寄存器分片复用。每次 K 内循环先从
shared memory 读取 `TM` 个 A 和 `TN` 个 B 到 `a_fragment`、`b_fragment`，再完成
`TM x TN` 外积。

本版本原样继承 v001.F 的四段参数，不包含循环展开、向量化加载、双缓冲或 warp-level
tiling 等其他优化。

`v002_F` 在相同40组方阵上筛选12组 `BM=BN`、`BK` 参数，最终采用：

| 范围 | BM/BN/BK/BlockSize |
|---|---:|
| ≤384 | `16/16/16/256` |
| 385–1536 | `64/64/32/256` |
| >1536 | `128/128/32/256` |
