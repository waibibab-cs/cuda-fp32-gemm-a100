# v001_block_tiling 命令说明

在仓库根目录运行。先用 `nvidia-smi` 选择空闲 GPU，以下示例中的 GPU 1 可按需替换。

## 构建

```bash
./scripts/build.sh
```

## v001_0 tile-size 完整实验

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v001_0_tiles.sh
```

该命令依次测试 tile 8、16、32 的正确性和性能，同时测试 v000 与 cuBLAS 作为对照，
并直接覆盖同版本的正式结果：

```text
results/correctness/v001_0.txt
results/raw/v001_0.csv
```

执行前应通过 `nvidia-smi` 选择空闲 A100，并相应修改 `CUDA_VISIBLE_DEVICES`。

默认分发在 M、N、K 均不超过 512 时使用 tile 16，其余情况使用 tile 32。可单独验证该入口。

```bash
./build/tests/gemm_correctness_test v001_0 --extended
./build/benchmark/gemm_benchmark --kernel v001_0 --shapes benchmark/shapes/square.txt --output build/v001_0.csv
```

测试单个矩阵尺寸：

```bash
./build/benchmark/gemm_benchmark \
  --kernel v001_0 \
  --m 1024 --n 1024 --k 1024 \
  --warmup 5 --iterations 20 \
  --output results/raw/v001_0_single.csv
```

## Nsight Compute 分析

```bash
./scripts/profile_ncu.sh v001_0
```

后续新增其他版本时，将以上命令中的版本名替换为对应名称。

## v001_1 线程重排与三组参数实验

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v001_1_fixed_smem.sh
```

该命令覆盖并生成：

```text
results/correctness/v001_1.txt
results/raw/v001_1.csv
```

CSV 包含以下三组 v001_1 参数，以及同场 v000 和 cuBLAS：

```text
BM32/BN32/BK32 + BlockSize 1024 -> 32x32 layout -> TM1/TN1
BM32/BN32/BK8  + BlockSize 256  -> 16x16 layout -> TM2/TN2
BM64/BN64/BK16 + BlockSize 256  -> 16x16 layout -> TM4/TN4
```

单独测试默认 v001_1：

```bash
./build/tests/gemm_correctness_test v001_1 --extended
./build/benchmark/gemm_benchmark --kernel v001_1 --shapes benchmark/shapes/square.txt --output build/v001_1.csv
```

使用 Nsight Compute 分析：

```bash
./scripts/profile_ncu.sh v001_1
```

## v001.F 参数筛选

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v001_f_sweep.sh
```

该命令在 `benchmark/shapes/square_40.txt` 的 40 个方阵尺寸上对 24 组参数执行正确性
检查和短迭代筛选，并覆盖生成：

```text
results/correctness/v001_F_sweep.txt
results/raw/v001_F_sweep.csv
```

其中 30 组尺寸满足 `M=N=K>=1280`，大矩阵占比为 75%。筛选使用 2 次 warmup 和
5 次正式迭代；脚本还会追加不计入 24 组搜索空间的 `v001_F_previous`、v001.1 和
cuBLAS 对照。最终选择的阈值策略需通过正式脚本以 5/20 次
重新测试。

正式测试：

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v001_f_final.sh
```

该命令测试最终四段分发策略；v001.F 与 cuBLAS 在每个尺寸上相邻测量，再追加同场
v001.1 和 v000，覆盖生成：

```text
results/correctness/v001_F.txt
results/raw/v001_F.csv
```
