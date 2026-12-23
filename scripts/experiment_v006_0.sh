#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
shapes="${project_dir}/benchmark/shapes/square_large_30.txt"
correctness_output="${project_dir}/results/correctness/v006_0.txt"
raw_output="${project_dir}/results/raw/v006_0.csv"

mkdir -p "$(dirname "${correctness_output}")" "$(dirname "${raw_output}")"

{
  "${project_dir}/build/tests/gemm_correctness_test" v006_0
  "${project_dir}/build/tests/gemm_correctness_test" v006_0_fixed_16_16_32_256
  "${project_dir}/build/tests/gemm_correctness_test" v006_0_fixed_32_32_32_256
  "${project_dir}/build/tests/gemm_correctness_test" v006_0_fixed_64_64_16_256
  "${project_dir}/build/tests/gemm_correctness_test" v006_0_fixed_128_128_32_256
} | tee "${correctness_output}"

warmup_output="${project_dir}/build/v006_0_gpu_warmup.csv"
"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v006_0 --m 8192 --n 8192 --k 8192 \
  --warmup 5 --iterations 1 --no-cublas \
  --output "${warmup_output}" >/dev/null
rm -f "${warmup_output}"

"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v006_0 --shapes "${shapes}" \
  --warmup 5 --iterations 20 \
  --output "${raw_output}"

"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v005_F --shapes "${shapes}" \
  --warmup 5 --iterations 20 --no-cublas --append \
  --output "${raw_output}"

"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v000_naive --shapes "${shapes}" \
  --warmup 5 --iterations 20 --no-cublas --append \
  --output "${raw_output}"
