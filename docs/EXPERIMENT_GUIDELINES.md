# GEMM 实验规范

[项目首页](../README.md) · [已发布的评测与图表](../results/README.md) · [形状集合](../benchmark/shapes/)

## 先确定比较对象

- `v00x_0` 等中间版本用于验证单项改动。固定分块、线程数和阈值，优先与上一版最终分发或直接前驱逐尺寸对比。新增中间版本默认使用 [30 组大方阵](../benchmark/shapes/square_large_30.txt)。早期版本的形状集以各自的 `commands.md` 为准。
- `v00x_F` 用于评估参数分发。在[固定的 40 组方阵](../benchmark/shapes/square_40.txt)上先短测候选，再让实际启动器重新跑正式测试。公布的数字来自启动器实际选中的配置。逐点取最快值只用于估计搜索上限。
- [里程碑评测](../scripts/benchmark_milestones.sh)单独保存同轮对比数据，所有参与的中间版本也跑相同 40 组方阵。跨版本总表使用本轮同尺寸的 `v000_naive` 和 cuBLAS 作为基线。
- 诊断采集单独运行。NCU 可能多次重放同一内核，采集结果用于解释硬件行为。比较吞吐时请另做 CUDA Event 计时。

## 数值验证

使用 Release 构建。选择一张空闲 GPU，检查 `nvidia-smi` 中的利用率、显存和其他进程。下方编号仅作示例。

```bash
./scripts/build.sh
export CUDA_VISIBLE_DEVICES=0
ctest --test-dir build --output-on-failure
```

[测试用例](../tests/test_correctness.cu)使用固定随机种子，校验行主序 `C = αAB + βC`。每个 CTest 内核项包含两组数据。

| 参考实现 | 数量 | 重点 |
|---|---:|---|
| [CPU](../reference/cpu_gemm.cpp) | 5 | 单元素、非整除尺寸、非默认 α 和 β |
| [cuBLAS](../reference/cublas_gemm.cu) | 22 | 分发阈值两侧、4096³、长宽不等、B 基址偏移 1 个 float、偶数和奇数行跨度、C 行尾保护 |

对每个有效元素计算绝对误差和相对误差，后者的分母为 `max(abs(reference), 1e-6)`。误差必须有限，且至少一项不超过 `1e-3`。C 行尾填充必须保持原值。CTest 覆盖主线与消融入口，单次测试不会穷举所有固定参数组合。可用下方命令检查指定配置。

```bash
./build/benchmark/gemm_benchmark --list-kernels
./build/tests/gemm_correctness_test v007_f_64_64_16_256 --extended
```

省略 `--extended` 时只运行 CPU 用例。对照组和待测内核使用相同的输入与初始 C，分别写入独立的输出数组。

## 同卡计时

1. 运行 `./scripts/benchmark_milestones.sh`。脚本检查 Release 构建，用 UUID 固定 GPU，并在 CTest 和各组运行之间检查其他计算进程。该检查不能保证独占设备，测试期间若遇到其他负载，建议重测整轮。
2. 先用 8192³ 预热设备，再对每个尺寸的每个实现预热 5 次、计时 20 次。每个尺寸的 A、B 只生成和上传一次。自研内核按参数顺序运行，最后测一次同尺寸 cuBLAS。每次调用都使用 `α=1, β=0` 和紧凑行跨度。
3. [计时器](../benchmark/gemm_benchmark.cu)用 CUDA Event 围住 20 次调用，取总时间除以 20。分配、主机与设备间复制、预热及结果写盘均在计时区间之外。小矩阵单次运行时间短，发射间隔对结果影响更大。
4. 仅在各组成功并核对记录数后覆盖四张计时表。绘图脚本再检查版本、尺寸、重复行、计时参数、环境字段和吞吐换算。自定义单点测试建议显式指定 `--output build/compare.csv`。
5. 同一版本的正式脚本会覆盖本机 `results/raw/` 和 `results/correctness/` 下的相应文件。需要比较多轮结果时请带上轮次字段。更新版本说明时应同时核对启动代码、实际配置及测试数据。
