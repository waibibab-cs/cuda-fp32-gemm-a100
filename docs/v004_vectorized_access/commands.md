# v004_vectorized_access 命令说明

在仓库根目录运行。先用 `nvidia-smi` 选择空闲 GPU，以下示例中的 GPU 1 可按需替换。

```bash
./scripts/build.sh
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v004_0.sh
```

脚本先执行正确性测试，再用一次不保留结果的8192方阵计算稳定 GPU 时钟。正式测试
使用与 v003.F 相同的40组方阵，每组执行5次 warmup 和20次正式迭代，并在同一张
GPU 上测试 v004.0、cuBLAS、v003.F 和 v000。脚本覆盖生成：

```text
results/correctness/v004_0.txt
results/raw/v004_0.csv
```

v004.F 的12组参数筛选命令：

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v004_f_sweep.sh
```

筛选阶段对每组配置执行2次 warmup 和5次正式迭代，覆盖生成：

```text
results/correctness/v004_F_sweep.txt
results/raw/v004_F_sweep.csv
```

筛选后选定的 v004.F 四段分发正式测试命令：

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/experiment_v004_f_final.sh
```

正式测试对每组执行5次 warmup 和20次迭代，并同场测试 v004.0、cuBLAS 和 v000，
覆盖生成：

```text
results/correctness/v004_F.txt
results/raw/v004_F.csv
```
