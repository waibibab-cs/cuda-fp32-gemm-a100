# v007_ampere_async

- `v007_0`：在v006.1基础上，仅将B的Global→Shared路径替换为16B Ampere
  `cp.async.cg`。B 基址和行跨度均 16 字节对齐、N/K 能够整除为完整的 B 分块时，
  启动器选择省去逐向量判断的快路径。A 的寄存器暂存
  转置、两套Shared buffer与计算流水保持不变。
- 保留线程映射、A/B的Shared→Register双缓冲以及计算与输出布局。
- 默认分发继承v006.F，具体参数与结果见`docs/v007_ampere_async/`。
- `v007_F`：保持相同B-only内核，在12组候选中选择五段shape-aware分发；具体阈值
  与最终40组结果见`docs/v007_ampere_async/`。
