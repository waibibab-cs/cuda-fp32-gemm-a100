# v003_warp_tiling 命令说明

在仓库根目录运行。先用 `nvidia-smi` 选择空闲 GPU，以下示例中的 GPU 1 可按需替换。

```bash
./scripts/build.sh
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v003_0.sh
```

脚本先执行 v003.0 正确性测试，再用一次不保留结果的8192方阵计算稳定 GPU 时钟。
正式性能测试使用 `benchmark/shapes/square_40.txt` 中与 v002.F 相同的40组方阵，每组
执行5次 warmup 和20次正式迭代，并在同一张 GPU 上测试 v003.0、cuBLAS、v002.F
和 v000。脚本覆盖生成：

```text
results/correctness/v003_0.txt
results/raw/v003_0.csv
```

## v003.F 参数筛选

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v003_f_sweep.sh
```

该脚本在相同40组方阵上测试12组参数，使用2次 warmup 和5次正式迭代，并追加同条件
v003.0 与 cuBLAS 对照。运行时覆盖生成：

```text
results/correctness/v003_F_sweep.txt
results/raw/v003_F_sweep.csv
```

正式测试：

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v003_f_final.sh
```

正式脚本先执行一次不保留数据的8192方阵预热，再使用5次 warmup 和20次正式迭代；
结果包含 v003.F、cuBLAS、v003.0 和 v000，并覆盖生成：

```text
results/correctness/v003_F.txt
results/raw/v003_F.csv
```
