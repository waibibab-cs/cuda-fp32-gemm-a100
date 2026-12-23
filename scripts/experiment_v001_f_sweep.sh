#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
shapes="${project_dir}/benchmark/shapes/square_40.txt"
correctness_output="${project_dir}/results/correctness/v001_F_sweep.txt"
raw_output="${project_dir}/results/raw/v001_F_sweep.csv"
variants=(
  v001_f_16_16_8_64
  v001_f_16_16_8_256
  v001_f_16_16_16_64
  v001_f_16_16_16_256
  v001_f_16_16_32_64
  v001_f_16_16_32_256
  v001_f_32_32_8_64
  v001_f_32_32_8_256
  v001_f_32_32_16_64
  v001_f_32_32_16_256
  v001_f_32_32_32_64
  v001_f_32_32_32_256
  v001_f_64_64_8_64
  v001_f_64_64_8_256
  v001_f_64_64_16_64
  v001_f_64_64_16_256
  v001_f_64_64_32_64
  v001_f_64_64_32_256
  v001_f_128_128_8_64
  v001_f_128_128_8_256
  v001_f_128_128_16_64
  v001_f_128_128_16_256
  v001_f_128_128_32_64
  v001_f_128_128_32_256
)

mkdir -p "$(dirname "${correctness_output}")" "$(dirname "${raw_output}")"

{
  for variant in "${variants[@]}"; do
    "${project_dir}/build/tests/gemm_correctness_test" "${variant}"
  done
  "${project_dir}/build/tests/gemm_correctness_test" v001_F_previous
} | tee "${correctness_output}"

for index in "${!variants[@]}"; do
  extra_args=()
  if (( index > 0 )); then
    extra_args+=(--append)
  fi
  "${project_dir}/build/benchmark/gemm_benchmark" \
    --kernel "${variants[index]}" \
    --shapes "${shapes}" \
    --warmup 2 --iterations 5 --no-cublas \
    --output "${raw_output}" \
    "${extra_args[@]}"
done

"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v001_F_previous \
  --shapes "${shapes}" \
  --warmup 2 --iterations 5 --no-cublas --append \
  --output "${raw_output}"

# Append v001.1 and cuBLAS under the same shapes and timing method.
"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v001_1 \
  --shapes "${shapes}" \
  --warmup 2 --iterations 5 --append \
  --output "${raw_output}"
