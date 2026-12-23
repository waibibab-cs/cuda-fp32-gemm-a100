#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
kernel_name="${1:-v000_naive}"
cd "${project_dir}"
./build/benchmark/gemm_benchmark \
  --kernel "${kernel_name}" \
  --shapes benchmark/shapes/square.txt \
  --warmup 5 \
  --iterations 20 \
  --output "results/raw/${kernel_name}.csv"
