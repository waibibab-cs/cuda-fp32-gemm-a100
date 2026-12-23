# v007_ampere_async 介绍

[内核源码](../../kernels/v007_ampere_async/kernel.cu) · [复现命令](commands.md) · [版本实验](performance-summary.md) · [统一评测](../../results/README.md)

## v007.0：仅对B使用Ampere `cp.async`

v007.0 沿用 v006.1 的计算逻辑和 v006.F 的参数分发，只把 B 矩阵的
Global Memory→Shared Memory路径由`LDG→staged_b寄存器→STS`替换为16B
`cp.async.cg`；A的寄存器暂存转置、两套Shared Memory buffer、warp线程映射、
Shared Memory→Register双缓冲、FMA循环和C写回布局全部保持不变。

每轮K tile的流水顺序为：

1. 使用普通float4 LDG把下一块A读入`staged_a`寄存器；
2. 使用16B `cp.async.cg`把下一块B直接提交到`next_b`，随后执行
   `cp.async.commit_group`；
3. 使用v006.1原有的两套A/B fragment计算当前`current_a/current_b`；
4. 当前tile计算结束后，将`staged_a`转置写入`next_a`；
5. 执行`cp.async.wait_group 0`与`__syncthreads()`，再交换两套Shared buffer。

因此B的异步复制能够与当前tile的LDS/FMA计算重叠，同时仍由块同步保证其他线程读取
`next_b` 前复制已经完成。编译时为每种配置生成两套模板实例。启动时若 B 基址 16 字节对齐、
`ldb % 4 == 0`、`N % BN == 0` 且 `K % BK == 0`，就选择 `FastAlignedB=true`，
省略 B 的逐向量检查。这个条件也适用于非方阵，与 M 能否整除 BM 无关。
通用路径仍对完整且对齐的向量使用异步复制，其余位置逐元素加载并对越界元素补零。主路径使用 `.cg` 绕过 L1，
因为Nsight Compute测得旧`.ca`实现的L1命中率仅约1.87%，B tile属于流式数据。

快路径把B向量数在编译期拆成完整slot和至多一个tail。以`64/64/16/256`为例，B tile
恰好包含256个float4，因此每个线程发出一条16B复制，不再执行运行时循环回边、目标
对齐判断和边界分支；`128/128/16/256`则每线程固定发出两条。

## 为什么只改B的路径

Global A按行主序存放，连续float4位于同一个M行的四个K位置；v006.1的Shared A却按
`tile_a[K][M]`转置存放，以便计算阶段在固定K下连续读取M方向元素。因此一个Global
float4必须被拆散写到四个不同Shared地址。`cp.async`只能执行连续Global地址到连续
Shared地址的4/8/16B复制，不能在复制时完成这种scatter transpose。

若强行让A使用`cp.async`，只能选择两类额外变化：

- 把一个float4拆成四条4B异步复制，显著增加复制指令并形成不利的Shared写入映射；
- 重新设计A的Shared布局和计算消费方式，使16B复制连续，但同时改变A的LDS/FMA调度。

前一版v007.0采用第二种方法，因而同时引入了A布局、4-K寄存器pack、三级stage和额外
地址计算，无法再把性能变化单独归因于`cp.async`。本次只改B，是因为B在Global和
Shared中都按N方向连续：一个Global float4可以无重排地映射到一个Shared float4，
能够真正用一条`LDGSTS.E.128`替换`LDG+中间寄存器+STS`，且无需改变计算阶段。

这种设计仍保持单变量边界：计算布局未变，新增代码只服务于B的`cp.async`。v006.1已经
提前发出下一tile的普通LDG，因此增量收益来自消除`staged_b`及显式STS，并要求异步路径
自身足够轻量；若为每个向量保留通用判断，控制开销反而会淹没这部分收益。

## Nsight Compute定位与修正

旧B-only实现以`64/64/16/256、2048³`与v006.1同配置采样：Global LD从2,129,920降到
1,081,344，Shared ST从5,242,880降到4,194,304，long-scoreboard、barrier和MIO-throttle
等待均下降，证明异步复制本身生效；但总执行指令从398,581,760增至420,315,136
（+5.45%），分支指令从13,811,712增至21,110,784（+52.85%），使耗时从1.434 ms
升到1.502 ms。分支效率仍为100%，说明问题不是warp divergence，而是所有线程反复执行
恒真的通用控制逻辑。

当前实现将完整对齐条件移到主机启动器，只保留编译期slot，并把`.ca`改为`.cg`。正式
30组同场长测中，v007.0相对v006.F每组都更快，逐shape平均提升2.67%，说明修正方向与
NCU证据一致。

## 继承的v006.F参数

作为非F版本，v007.0不重新搜索参数，完整继承v006.F的四段分发：

| 方阵尺寸范围 | BM/BN/BK/BlockSize | TM/TN | 两级Shared Memory |
|---|---:|---:|---:|
| `≤128` | `16/16/32/256` | `1/1` | 8 KiB |
| `129–384` | `32/32/32/256` | `2/2` | 16 KiB |
| `385–3840` | `64/64/16/256` | `4/4` | 16 KiB |
| `>3840` | `128/128/16/256` | `8/8` | 32 KiB |

默认入口为`v007_0`，四个`v007_0_fixed_*`入口与上表逐项对应，用于验证所有实际模板。
Release SASS确认B主路径生成`LDGSTS.E.128`。对齐快路径的四个模板分别使用31、36、
51、124个寄存器/线程，均无local-memory spill。

## v007.F：当前B-only内核参数搜索

v007.F保持当前v007.0的B-only `cp.async`逻辑不变，在历史F版本共用的
`square_40.txt`上搜索`BM=BN∈{16,32,64,128}`、`BK∈{8,16,32}`、
`BlockSize=256`的12组组合。40组方阵覆盖64到8192，其中30组满足
`M=N=K≥1280`。12个`v007_f_*`入口全部指向当前v007.0模板。连续分段优化最终选择：

| 方阵尺寸范围 | BM/BN/BK/BlockSize |
|---|---:|
| `≤128` | `16/16/32/256` |
| `129–256` | `32/32/32/256` |
| `257–384` | `32/32/16/256` |
| `385–3840` | `64/64/16/256` |
| `>3840` | `128/128/16/256` |

新扫描中`64/64/16`在1280–3840区间整体优于旧F版采用的`64/64/8`，说明通用控制
开销消除后无需再用更小BK规避循环开销。正式5次warmup、20次计时的40组长测中，
该分发平均达到cuBLAS的92.69%，标准差14.02个百分点；详细结果见
`performance-summary.md`。
