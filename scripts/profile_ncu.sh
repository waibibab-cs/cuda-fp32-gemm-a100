#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
kernel_name="${1:-v000_naive}"
cd "${project_dir}"
"${NCU_BIN:-ncu}" --set full --kernel-name "regex:.*gemm_.*kernel.*" --launch-count 1 \
  ./build/benchmark/gemm_benchmark \
  --kernel "${kernel_name}" \
  --m 1024 --n 1024 --k 1024 \
  --warmup 0 --iterations 1 --no-cublas \
  --output "results/raw/${kernel_name}_profile_run.csv"
