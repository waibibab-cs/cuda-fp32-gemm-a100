#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
shapes="${project_dir}/benchmark/shapes/square_40.txt"
correctness_output="${project_dir}/results/correctness/v002_0.txt"
raw_output="${project_dir}/results/raw/v002_0.csv"

mkdir -p "$(dirname "${correctness_output}")" "$(dirname "${raw_output}")"

"${project_dir}/build/tests/gemm_correctness_test" v002_0 \
  | tee "${correctness_output}"

# Bring the GPU to a stable compute clock before the timed pass. This output is
# temporary and is removed immediately; it is not part of the experiment data.
warmup_output="${project_dir}/build/v002_0_gpu_warmup.csv"
"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v002_0 --m 8192 --n 8192 --k 8192 \
  --warmup 5 --iterations 1 --no-cublas \
  --output "${warmup_output}" >/dev/null
rm -f "${warmup_output}"

"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v002_0 --shapes "${shapes}" \
  --warmup 5 --iterations 20 \
  --output "${raw_output}"

"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v001_F --shapes "${shapes}" \
  --warmup 5 --iterations 20 --no-cublas --append \
  --output "${raw_output}"

"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v000_naive --shapes "${shapes}" \
  --warmup 5 --iterations 20 --no-cublas --append \
  --output "${raw_output}"
