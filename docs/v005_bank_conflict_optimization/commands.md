# v005 运行命令

在仓库根目录运行。先用 `nvidia-smi` 选择空闲 GPU，以下示例中的 GPU 0 可按需替换。

## v005.0

```bash
./scripts/build.sh
CUDA_VISIBLE_DEVICES=0 ./scripts/experiment_v005_0.sh
```

脚本先验证默认调度和固定 `128/128/8/256` 重排内核的正确性，再用5次warmup、20次正式迭代测试
`benchmark/shapes/square_large_30.txt` 中的30组大方阵，并同场运行 v004.F、v000
和 cuBLAS。原始结果覆盖写入：

- `results/correctness/v005_0.txt`
- `results/raw/v005_0.csv`

## v005.1

```bash
./scripts/build.sh
CUDA_VISIBLE_DEVICES=0 ./scripts/experiment_v005_1.sh
```

脚本验证默认调度与固定 `128/128/8/256` Z-order内核的正确性，再用相同30组大方阵、
5次warmup和20次正式迭代同场测试v005.1、v005.0、v000和cuBLAS。结果覆盖写入：

- `results/correctness/v005_1.txt`
- `results/raw/v005_1.csv`

## v005.F 参数搜索

```bash
./scripts/build.sh
CUDA_VISIBLE_DEVICES=0 ./scripts/experiment_v005_f_sweep.sh
```

搜索使用 `square_40.txt` 的40组方阵、2次warmup和5次正式迭代，原始输出为：

- `results/correctness/v005_F_sweep.txt`
- `results/raw/v005_F_sweep.csv`

## v005.F 正式测试

```bash
./scripts/build.sh
CUDA_VISIBLE_DEVICES=0 ./scripts/experiment_v005_f_final.sh
```

正式测试使用相同40组方阵、5次warmup和20次正式迭代，同场运行v005.F、v005.1、
v000和cuBLAS，结果覆盖写入：

- `results/correctness/v005_F.txt`
- `results/raw/v005_F.csv`
