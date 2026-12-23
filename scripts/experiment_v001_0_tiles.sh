#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
variants=(v001_0_tile8 v001_0_tile16 v001_0_tile32)
correctness_output="${project_dir}/results/correctness/v001_0.txt"
raw_output="${project_dir}/results/raw/v001_0.csv"

mkdir -p "$(dirname "${correctness_output}")" "$(dirname "${raw_output}")"

{
  for variant in "${variants[@]}"; do
    "${project_dir}/build/tests/gemm_correctness_test" "${variant}"
  done
} | tee "${correctness_output}"

for index in "${!variants[@]}"; do
  extra_args=()
  if (( index > 0 )); then
    extra_args+=(--append)
  fi
  "${project_dir}/build/benchmark/gemm_benchmark" \
    --kernel "${variants[index]}" \
    --shapes "${project_dir}/benchmark/shapes/square.txt" \
    --warmup 5 --iterations 20 --no-cublas \
    --output "${raw_output}" \
    "${extra_args[@]}"
done

"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v000_naive \
  --shapes "${project_dir}/benchmark/shapes/square.txt" \
  --warmup 5 --iterations 20 --no-cublas --append \
  --output "${raw_output}"

"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v001_0_tile16 \
  --shapes "${project_dir}/benchmark/shapes/square.txt" \
  --warmup 5 --iterations 20 --cublas-only --append \
  --output "${raw_output}"
