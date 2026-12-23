# 命令说明

在仓库根目录运行。先用 `nvidia-smi` 选择空闲 GPU，可用 `export CUDA_VISIBLE_DEVICES=0` 指定设备。

## 1. 构建 SM80/A100 版本

```bash
./scripts/build.sh
```

等价的完整命令为：

```bash
mkdir -p build/.ccache-tmp
export CCACHE_TEMPDIR="$PWD/build/.ccache-tmp"
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DGEMM_CUDA_ARCHITECTURES=80
cmake --build build --parallel
```

## 2. 运行 v000_naive 正确性测试

```bash
./scripts/test.sh
```

测试输出同时保存到：

```text
results/correctness/v000_naive.txt
```

或者直接运行测试程序：

```bash
./build/tests/gemm_correctness_test
```

测试覆盖普通尺寸、不能被 `16 x 16` block 整除的尺寸以及非默认 `alpha`、`beta`。

## 3. 快速测试单个 shape

```bash
./build/benchmark/gemm_benchmark \
  --m 1024 --n 1024 --k 1024 \
  --warmup 5 \
  --iterations 20 \
  --output results/raw/v000_naive_single.csv
```

默认依次测试 `v000_naive` 和 cuBLAS，覆盖写入同一个 CSV。若只测试
`v000_naive`，添加 `--no-cublas`：

```bash
./build/benchmark/gemm_benchmark \
  --m 1024 --n 1024 --k 1024 \
  --warmup 5 --iterations 20 --no-cublas \
  --output results/raw/v000_naive_only.csv
```

## 4. 批量测试并输出原始数据

```bash
./scripts/benchmark.sh
```

等价命令为：

```bash
./build/benchmark/gemm_benchmark \
  --shapes benchmark/shapes/square.txt \
  --warmup 5 \
  --iterations 20 \
  --output results/raw/v000_naive.csv
```

测试其他矩阵形状：

```bash
./build/benchmark/gemm_benchmark \
  --shapes benchmark/shapes/rectangular.txt \
  --warmup 5 \
  --iterations 20 \
  --output results/raw/v000_naive_rectangular.csv
```

shape 文件每行格式为 `M N K`，空行和以 `#` 开头的行会被忽略。

CSV 字段包括 UTC 时间、GPU 名称、CUDA runtime/driver 版本、实现名称、数据类型、
布局、M/N/K、warmup 次数、迭代次数、平均耗时和 TFLOP/s。默认覆盖同名 CSV；仅在
显式传入 `--append` 时追加数据。

## 5. 可选：使用 Nsight Compute 分析 v000_naive

```bash
./scripts/profile_ncu.sh
```

该命令只运行一个 shape 和一次正式迭代，避免分析时重复采集大量 kernel。
