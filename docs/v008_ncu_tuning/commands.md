# v008.0 采集与复现

[40 组精简指标](../../results/raw/v008_0_ncu.csv)已随仓库提供。只查看[诊断结论](performance-summary.md)或运行 `python3 scripts/plot_results.py` 无需 GPU 性能计数器权限。

## 重新采集

在仓库根目录执行。先运行 `nvidia-smi` 选择空闲 A100，将示例的 0 换成实际编号。采集环境需要 Nsight Compute、可用的 GPU 性能计数器权限以及支持 `.ncu-repz` 的版本。已有报告使用 Nsight Compute 2026.3.1。如 `ncu` 未在 PATH 中，可用环境变量 `NCU_BIN` 指定可执行文件。

```bash
./scripts/build.sh
export CUDA_VISIBLE_DEVICES=0
ctest --test-dir build -R gemm_v008_0_correctness --output-on-failure
./scripts/experiment_v008_0_ncu.sh
./scripts/summarize_v008_0_ncu.py
```

采集脚本先检查默认入口和五个固定配置，然后按 [square_40.txt](../../benchmark/shapes/square_40.txt) 逐个采集目标内核。
每个尺寸只选择一次启动。NCU 为收集计数器会重放内核，普通计时请使用[同卡基准](../../scripts/benchmark_milestones.sh)。

- `results/correctness/v008_0.txt` 保存正确性检查记录。
- `results/ncu/v008_0/` 保存每个尺寸的报告、原始指标 CSV、日志和 `status.tsv`。
- 已有非空报告和相应 CSV 的尺寸会跳过。中断后可再次执行采集脚本。更换内核或设备时请使用独立工作目录，防止旧报告混入。
- 汇总脚本要求所有 40 份 CSV 齐全，生成 `results/raw/v008_0_ncu.csv`。再次运行出图脚本即可刷新分析图。
