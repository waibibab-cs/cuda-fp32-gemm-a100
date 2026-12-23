# v008_ncu_tuning 性能与NCU总结

## 测试范围与口径

v008.0当前是与v007.F计算实现和五段分发一致的诊断基线，尚未引入NCU驱动的代码
优化。测试设备为NVIDIA A100-SXM4-40GB，Release构建；正确性覆盖默认入口及五个实际
模板，全部通过。Nsight Compute 2026.3.1逐个采集`square_40.txt`中的40组方阵，每个
shape只捕获一次目标kernel，共46次metric replay。40份`.ncu-repz`和40份raw CSV全部
有效，无失败记录。

下表中的TFLOP/s由NCU记录的kernel duration换算，仅用于本次报告内部比较。NCU会进行
metric replay，因此不能直接与普通benchmark CSV混用。完整统一数据位于
[`results/raw/v008_0_ncu.csv`](../../results/raw/v008_0_ncu.csv)。另见[采集命令](commands.md)与[同卡基准](../../results/README.md)。

## 五个参数区间汇总

| 参数BM/BN/BK/BS | shape数 | 范围 | 平均TFLOP/s | 平均FMA利用率 | 平均L1TEX利用率 | 平均DRAM利用率 | 平均实际occupancy | 寄存器/线程 | 动态SMem | 额外Shared wavefront |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `16/16/32/256` | 2 | 64–128 | 0.30 | 2.83% | 11.21% | 1.10% | 12.59% | 31 | 8 KiB | 18.75% |
| `32/32/32/256` | 1 | 256 | 2.19 | 16.35% | 26.24% | 3.35% | 12.38% | 36 | 16 KiB | 26.60% |
| `32/32/16/256` | 1 | 384 | 3.81 | 28.97% | 43.41% | 3.85% | 16.57% | 39 | 8 KiB | 12.55% |
| `64/64/16/256` | 19 | 512–3840 | 11.23 | 77.29% | 57.82% | 6.87% | 34.88% | 54 | 16 KiB | 13.40% |
| `128/128/16/256` | 17 | 4096–8192 | 13.36 | 89.91% | 33.84% | 6.80% | 24.35% | 124 | 32 KiB | 13.47% |

## 诊断结论与候选优化方向

### 1. 64–384首先受并行度不足限制

64、128、256、384方阵分别只有约0.02、0.07、0.10、0.22 waves/SM；实际occupancy仅
12.38%–16.57%，FMA利用率仅0.90%–28.97%。这不是单个warp内部流水线不够深，而是
整个grid不足以填满108个SM。下一阶段应评估更小的BM/BN和更小BlockSize，或只对小
shape采用split-K等增加CTA数量的方法。仅继续优化大tile内部FMA无法解决这个瓶颈。

### 2. Shared store 冲突集中，优先检查 A 的转置写入

额外Shared wavefront占总Shared wavefront的12.55%–26.60%；在40组数据中，
**99.94%–100%** 的 bank conflict 计入 Shared store。这个占比描述冲突的来源，
不能当作耗时占比。汇总计数器只能区分操作类型，具体指令的贡献还需逐处验证。
结合规则方阵走 B 异步路径的事实，优先检查 A 从连续 Global `float4` 拆开写入转置布局的四条标量 STS。

```cpp
next_a[(load_col + 0) * BM + load_row] = value.x;
next_a[(load_col + 1) * BM + load_row] = value.y;
next_a[(load_col + 2) * BM + load_row] = value.z;
next_a[(load_col + 3) * BM + load_row] = value.w;
```

当`BM`为32的倍数时，不同K行具有相同bank起点。例如`BK=16`时一个warp内每4个lane
共享`load_row`，却写入间隔4个K行的地址，形成4-way STS冲突；`32/32/32`配置中同组
扩大为8个lane，因而256方阵的额外wavefront最高，达到26.60%。下一阶段的首要通用
候选是重新设计A的Shared swizzle或协同转置写入映射，同时必须保持固定K下M方向的
`float4`连续读取，不能简单加一个破坏16B对齐的padding。

### 3. 中大矩阵不是DRAM带宽瓶颈

`64/64/16`区间平均FMA利用率77.29%，随shape增大从512时的37.88%上升到3840时的
89.40%；`128/128/16`区间平均达到89.91%，8192时达到92.00%。相反，两段的DRAM
利用率平均只有6.87%和6.80%。因此不应继续以增加Global Memory带宽为主要方向；
`.cg`绕过低命中L1的B流式加载仍然合理。中大shape的主要改进空间是减少A的冲突STS、
控制指令和同步开销，同时保持当前FMA ILP。

### 4. 大tile低occupancy是资源权衡，不是单独根因

`128/128/16`使用124个寄存器/线程和32 KiB动态Shared Memory，寄存器限制每个SM最多
驻留2个CTA，理论occupancy为25%，实测平均24.35%。但该区间仍有平均1.82个eligible
warp/调度周期，FMA利用率接近90%；盲目压低寄存器数可能破坏8×8累加器的ILP，甚至
产生spill。下一阶段只有在不产生local load/store且FMA利用率不下降时，才应接受减少
寄存器的修改。

### 5. 已排除spill和分支发散，但仍有可删除的统一分支

40组报告中local load、local store和divergent branch均为0。大tile的分支指令占总指令
约1.40%，`64/64/16`区间平均约2.77%，且分支效率为100%；说明问题不是warp divergence，
而是所有线程共同执行边界、对齐和循环控制。规则整除shape可以增加编译期`FullTile`
快路径，删除A加载、C写回等处必然为真的运行期检查；非规则shape继续保留安全慢路径。

## 下一阶段验证顺序

1. 先实现规则shape的`FullTile`编译期快路径，验证branch/总指令是否下降；
2. 再实现保持A的16B连续消费方式的Shared swizzle，验证STS conflict与额外wavefront；
3. 单独为64–384评估增加CTA并行度的专用配置，不影响中大shape；
4. 每项修改分别重新采集对应NCU指标并跑普通benchmark，逐项补充
   “NCU证据→代码修改→指标变化→性能变化”，不将多项修改混在一次实验中。
