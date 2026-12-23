# v002_register_tiling 命令说明

在仓库根目录运行。先用 `nvidia-smi` 选择空闲 GPU，以下示例中的 GPU 1 可按需替换。

```bash
./scripts/build.sh
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v002_0.sh
```

脚本先用一次不保留结果的 8192 方阵计算稳定 GPU 时钟，再使用
`benchmark/shapes/square_40.txt` 的 40 个方阵尺寸，每组 5 次 warmup 和 20 次正式
迭代。脚本依次运行 v002.0 与 cuBLAS、v001.F、v000，并覆盖生成：

```text
results/correctness/v002_0.txt
results/raw/v002_0.csv
```

## v002.F 参数筛选

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v002_f_sweep.sh
```

该脚本在相同40组方阵尺寸上测试12组参数，筛选使用2次 warmup 和5次正式迭代，并
追加同条件 v002.0 与 cuBLAS 对照。运行时覆盖生成：

```text
results/correctness/v002_F_sweep.txt
results/raw/v002_F_sweep.csv
```

正式测试：

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v002_f_final.sh
```

正式脚本先执行一次不保留数据的8192方阵预热，再使用5次 warmup 和20次正式迭代；
结果包含 v002.F、cuBLAS、v002.0 和 v000，并覆盖生成：

```text
results/correctness/v002_F.txt
results/raw/v002_F.csv
```
