# CUDA FP32 GEMM · 从朴素乘法到 Ampere 异步复制

![CUDA](https://img.shields.io/badge/CUDA-13.5-507521) ![GPU](https://img.shields.io/badge/A100-SM80-007D74) ![C++](https://img.shields.io/badge/C%2B%2B-17-37598C) ![CMake](https://img.shields.io/badge/CMake-3.24%2B-475C70) [![License](https://img.shields.io/badge/License-MIT-475C70)](LICENSE) [![Blog](https://img.shields.io/badge/Blog-%E4%BC%98%E5%8C%96%E5%AE%9E%E6%88%98%E5%85%A8%E8%AE%B0%E5%BD%95-007D74)](https://waibibab-cs.github.io/post/CUDA_FP32_GEMM_A100_-you-hua-shi-zhan.html)

本项目用 CUDA C++ 实现行主序 FP32 矩阵乘法 `C = αAB + βC`，逐版记录代码、分块参数和性能变化。自研内核使用 CUDA Core，参照实现调用 [cuBLAS SGEMM](reference/cublas_gemm.cu)。

**在一张 A100-SXM4-40GB 上，`v007_F` 在 40 组方阵中平均达到 cuBLAS 的 92.55%，峰值为 16.77 TFLOP/s（4608³）。** 在 30 组大方阵上，平均吞吐从 `v000_naive` 的 2.54 提高到 15.67 TFLOP/s。对小 M 的推理形状，方阵分发的表现明显较弱，`16×4096×4096` 仅达到 cuBLAS 的 8.67%。

![40 组方阵上 8 个版本的吞吐和相对 cuBLAS 性能，竖线标出 v007.F 的分发阈值](results/figures/01_evolution_tflops_curves.png)

[优化实战博客](https://waibibab-cs.github.io/post/CUDA_FP32_GEMM_A100_-you-hua-shi-zhan.html) · [评测数据与统计方法](results/README.md) · [实验规范](docs/EXPERIMENT_GUIDELINES.md) · [v007.F 内核](kernels/v007_ampere_async/kernel.cu) · [NCU 分析](docs/v008_ncu_tuning/performance-summary.md)

## 快速复现

**只看图表**可以跳过 CUDA 构建。安装 Python 依赖后直接运行下方最后一条命令。仓库已收录出图所需的全部数据。

```bash
python3 -m pip install -r requirements.txt
```

**重新测量**需要 Linux、Bash、CMake ≥ 3.24、支持 C++17 的编译器、CUDA Toolkit、cuBLAS 和 SM80 或更新架构的 GPU。本次使用 CUDA 13.5 和 SM80。请先用 `nvidia-smi` 确认 GPU 空闲，多卡环境可用 `export CUDA_VISIBLE_DEVICES=0` 指定一张卡，编号按实际情况替换。

```bash
./scripts/build.sh
ctest --test-dir build --output-on-failure
./scripts/benchmark_milestones.sh
python3 scripts/plot_results.py
```

- 构建默认为 Release、SM80。其他设备可按工具链支持情况指定目标，例如 `GEMM_CUDA_ARCHITECTURES=89 ./scripts/build.sh`。这里的性能数据仅覆盖 A100。
- CTest 检查 19 个内核入口，每个入口有 5 个 CPU 和 22 个 cuBLAS 对照用例，另有 1 个命令行测试。
- 基准脚本单独运行时也会先执行 CTest。未指定 GPU 时脚本会选择空闲 A100，随后用设备 UUID 固定四组实验。成功后更新 [四张计时表](results/summary/)，出图脚本另行刷新 [5 张图](results/figures/) 并打印分层统计。
- 只比较两个版本时可以用下面的命令。默认会追加一次同尺寸的 cuBLAS 测量，输出文件每次覆盖，传入 `--append` 才会保留原有行。

```bash
./build/benchmark/gemm_benchmark --list-kernels
./build/benchmark/gemm_benchmark --kernel v006_F --kernel v007_F \
  --m 2048 --n 2048 --k 2048 --output build/compare.csv
```

## 版本演进

下表来自[同一轮 40 组方阵测试](results/summary/milestones_square_40.csv)。每个尺寸先计算吞吐与同尺寸 cuBLAS 的比值，再对尺寸等权平均。大方阵指 `M=N=K≥1280`。点击版本查看源码，点击方法查看设计、命令和版本实验。

| 版本 | 方法 | 全部 40 组 / % cuBLAS | 大方阵 / TFLOP/s | 大方阵 / % cuBLAS | 观察 |
|---|---|---:|---:|---:|---|
| [`v000_naive`](kernels/v000_naive/kernel.cu) | [每线程一个输出](docs/v000_naive/introduction.md) | 22.14 | 2.542 | 15.09 | 建立全局内存直接读取的基线 |
| [`v001_F`](kernels/v001_block_tiling/kernel.cu) | [共享内存分块](docs/v001_block_tiling/introduction.md) | 54.72 | 9.539 | 56.13 | 同一线程块复用 A、B 两个分块 |
| [`v002_F`](kernels/v002_register_tiling/kernel.cu) | [寄存器分块](docs/v002_register_tiling/introduction.md) | 55.13 | 9.599 | 56.44 | 用寄存器分片计算外积，全集增加 0.41 个百分点 |
| [`v003_F`](kernels/v003_warp_tiling/kernel.cu) | [4×8 warp 映射](docs/v003_warp_tiling/introduction.md) | 54.61 | 9.850 | 57.95 | 全集下降 0.52 个百分点，大矩阵增加 1.50 个百分点 |
| [`v004_F`](kernels/v004_vectorized_access/kernel.cu) | [`float4` 与 A 转置](docs/v004_vectorized_access/introduction.md) | 79.12 | 13.616 | 80.36 | 向量化与参数分发合计增加 24.51 个百分点 |
| [`v005_F`](kernels/v005_bank_conflict_optimization/kernel.cu) | [4×4 子块与 Z-order](docs/v005_bank_conflict_optimization/introduction.md) | 81.85 | 14.129 | 83.32 | 调整同一组线程读取 A、B 时的地址分布 |
| [`v006_F`](kernels/v006_double_buffer/kernel.cu) | [两级双缓冲](docs/v006_double_buffer/introduction.md) | 89.31 | 15.391 | 90.79 | 单加寄存器双缓冲曾退化，加入整块预取后提速 |
| [`v007_F`](kernels/v007_ampere_async/kernel.cu) | [B 使用 `cp.async.cg`](docs/v007_ampere_async/introduction.md) | 92.55 | 15.671 | 92.44 | 保留 A 转置，用五段阈值分发 |
| [`v008_0`](kernels/v008_ncu_tuning/kernel.cu) | [Nsight Compute 诊断](docs/v008_ncu_tuning/introduction.md) | — | — | — | 复用 v007.F 逻辑，单独保存 40 组计数器 |

`_F` 表示参数筛选后的分发版本。相邻两行可能同时改变了实现和分发，若要判断单项改动的影响，应查看[中间版本对照](results/README.md)。例如，在 30 组大方阵上，`v006_0` 相对 `v005_F` 逐尺寸平均慢 1.77%，`v006_1` 再加入全局内存到共享内存的双缓冲后，相对 `v006_0` 平均快 5.36%。

![全部方阵和大方阵的平均相对吞吐及版本间变化](results/figures/02_optimization_ladder.png)

**如何读标准差**　`v007_F` 在 40 个尺寸上的总体标准差为 13.68 个百分点。只看 4096 至 8192 的 17 组时降到 2.85 个百分点。固定尺寸做 5 轮复测，7 个抽检尺寸的吞吐变异系数均不超过 0.30%。[分层表](results/README.md)保留了 1280³ 处 cuBLAS 吞吐下降的实测点，并列出它对统计量的影响。

## 三个值得看源码的地方

### 共享内存读地址如何随线程映射变化

当每线程负责 8×8 个输出时，[v005.0](docs/v005_bank_conflict_optimization/introduction.md) 将这块输出拆成四个 4×4 子块。同组 8 个 lane 读 B 的起始列间距从 8 变成 4，恰好覆盖 32 个连续的 FP32 元素。v005.1 再用 Z-order 让相邻 lane 共享 B 地址，间隔两个 lane 的线程共享 A 地址。按该版本的向量读取模型，一对 A、B 的 `LDS.128` 预计需要的 wavefront 数依次为 **10 → 6 → 4**。这是特定布局下的模型估算，整次 GEMM 还涉及多次读取、写入和同步。

### 为什么只对 B 使用异步复制

[v007.0](docs/v007_ampere_async/introduction.md) 中的 B 在全局内存与共享内存里都沿 N 连续，可以直接做 16 字节 `cp.async.cg`。A 的连续 4 个值沿 K 分布，写入转置布局后分散到 4 个位置，因此保留寄存器中转。启动器按 B 的对齐情况及 N、K 整除关系选择预编译模板。满足条件的非方阵也能走快路径。

[v007.F 的 12 组分块参数和五段分发热力图](results/figures/03_v007_tile_sweep_heatmap.png)中，红框标出实际选择的配置。每段优先考虑整个区间的平均表现，单点最快的配置可能不同。

### 共享内存写入还有多少冲突

[v008.0 的 NCU 报告](docs/v008_ncu_tuning/performance-summary.md)显示，40 个尺寸中 **99.94%–100% 的共享内存 bank conflict 计入 store**。这个比例的分母是冲突次数。结合 A 转置时的跨行写入，下一步可以通过改变 A 的写入映射来验证其贡献。4096 至 8192 区间的 FMA 管线利用率平均为 89.91%，DRAM 利用率为 6.80%，实际 occupancy 为 24.35%。

![NCU 三联图展示各尺寸的利用率、不同分块的 warp 等待原因和共享内存冲突](results/figures/04_ncu_microarch_diagnostics.png)

## 适用范围和下一步

- **小 M**　当前策略按 `max(M,N,K)` 分发。`16×4096×4096` 选到 128×128 分块，只有 32 个线程块，每块只有 1/8 的输出行有效。可以分别按 M、N、K 搜索矩形分块，在独立形状集上验证。
- **边界尺寸**　只把 N 从 4096 改为 4098，`v007_F` 吞吐从 15.85 降到 14.40 TFLOP/s。可将内部完整分块与边缘分块拆开，为内部生成 `FullTile` 特化。行跨度、对齐和分块数同时改变，需单独控制变量。
- **A 转置**　尝试共享内存地址重排（swizzle），同步检查写入冲突、读取连续性和总耗时。
- **其他精度**　后续若引入 TF32 或 FP16 Tensor Core，需要独立的误差标准和性能基线。

![非方阵、小 M、对齐尺寸与相邻边界尺寸的相对性能](results/figures/05_generalization_and_edge.png)

## 仓库结构

```text
include/gemm/   GemmParams、异步启动接口和注册表声明
src/            参数校验与统一入口 gemm::launch
kernels/        版本实现、固定配置和内核注册表
reference/      CPU 计算与 cuBLAS 行主序适配
tests/          正确性用例和 CTest 注册
benchmark/      CUDA Event 计时程序与形状集合
scripts/        构建、基准、扫参、NCU 采集和绘图
docs/           实验规范、每版设计、命令与历史性能报告
results/        可复现的数据表和图表
```

## 参考与许可

硬件峰值参照 [NVIDIA A100 规格](https://www.nvidia.com/en-us/data-center/a100/)。异步复制、矩阵乘法接口和计数器定义分别参见 [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async)、[cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) 和 [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

本项目采用 [MIT 许可证](LICENSE)。
