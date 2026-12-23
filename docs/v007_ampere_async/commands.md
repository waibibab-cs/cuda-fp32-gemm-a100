# v007.0 B-only `cp.async`运行命令

在仓库根目录运行。先用 `nvidia-smi` 选择空闲 GPU，以下示例中的 GPU 0 可按需替换。

在项目根目录完成Release构建：

```bash
./scripts/build.sh
```

选择空闲A100并运行完整正确性与性能实验：

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/experiment_v007_0.sh
```

脚本使用30组`M=N=K≥1280`方阵，执行5次warmup和20次计时，结果覆盖写入：

- `results/correctness/v007_0.txt`
- `results/raw/v007_0.csv`

CSV包含同场`v007_0`、cuBLAS、`v006_F`和`v000_naive`原始数据。

当前`v007_0`仅异步复制B，完整保留v006.1的A转置和计算路径；B 基址 16 字节对齐且 `ldb` 为 4 的倍数、N 与 K 能分别被 BN 与 BK 整除时使用
`cp.async.cg` 快路径。其他情况使用逐向量检查的通用模板。脚本会直接覆盖同名旧结果，
不保留被替换实现的备份。

## v007.F 参数搜索

以下命令基于当前B-only v007.0搜索12组参数，并覆盖旧的v007.F扫描结果：

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/experiment_v007_f_sweep.sh
```

搜索使用40组历史一致方阵、2次warmup和5次计时，覆盖写入：

- `results/correctness/v007_F_sweep.txt`
- `results/raw/v007_F_sweep.csv`

完成筛选后运行最终shape-aware分发：

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/experiment_v007_f_final.sh
```

最终实验执行5次warmup和20次计时，覆盖写入：

- `results/correctness/v007_F.txt`
- `results/raw/v007_F.csv`

最终CSV包含同场`v007_F`、cuBLAS、`v007_0`和`v000_naive`各40行；扫描CSV保留
12组候选、`v007_0`和cuBLAS，作为当前五段分发选择的原始依据。
