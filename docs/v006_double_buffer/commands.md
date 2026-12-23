# v006.0 运行命令

在仓库根目录运行。先用 `nvidia-smi` 选择空闲 GPU，以下示例中的 GPU 0 可按需替换。

```bash
./scripts/build.sh
CUDA_VISIBLE_DEVICES=0 ./scripts/experiment_v006_0.sh
```

脚本依次验证默认入口和四个继承参数模板实例，预热GPU，然后在
`benchmark/shapes/square_large_30.txt` 的30组大方阵上用5次warmup、20次正式迭代
同场测试v006.0、v005.F、v000和cuBLAS。原始结果覆盖写入：

- `results/correctness/v006_0.txt`
- `results/raw/v006_0.csv`

## v006.1

```bash
./scripts/build.sh
CUDA_VISIBLE_DEVICES=0 ./scripts/experiment_v006_1.sh
```

脚本验证默认入口和四个固定模板实例，并在相同30组大方阵上使用5次warmup、20次
正式迭代，同场测试v006.1、v006.0、v000和cuBLAS。结果覆盖写入：

- `results/correctness/v006_1.txt`
- `results/raw/v006_1.csv`

## v006.F 参数搜索

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/experiment_v006_f_sweep.sh
```

搜索使用 `square_40.txt`、2次warmup和5次正式迭代，输出覆盖写入
`results/correctness/v006_F_sweep.txt` 与 `results/raw/v006_F_sweep.csv`。

## v006.F 正式测试

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/experiment_v006_f_final.sh
```

正式测试使用相同40组方阵、5次warmup和20次正式迭代，同场运行v006.F、v006.1、
v000和cuBLAS，结果覆盖写入 `results/correctness/v006_F.txt` 与
`results/raw/v006_F.csv`。
