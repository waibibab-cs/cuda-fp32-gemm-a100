#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
shapes="${project_dir}/benchmark/shapes/square_40.txt"
correctness_output="${project_dir}/results/correctness/v001_F.txt"
raw_output="${project_dir}/results/raw/v001_F.csv"

mkdir -p "$(dirname "${correctness_output}")" "$(dirname "${raw_output}")"

"${project_dir}/build/tests/gemm_correctness_test" v001_F \
  | tee "${correctness_output}"

"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v001_F --shapes "${shapes}" \
  --warmup 5 --iterations 20 \
  --output "${raw_output}"

"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v001_1 --shapes "${shapes}" \
  --warmup 5 --iterations 20 --no-cublas --append \
  --output "${raw_output}"

"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v000_naive --shapes "${shapes}" \
  --warmup 5 --iterations 20 --no-cublas --append \
  --output "${raw_output}"
