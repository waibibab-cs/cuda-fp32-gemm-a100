#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
shapes="${project_dir}/benchmark/shapes/square_40.txt"
correctness_output="${project_dir}/results/correctness/v003_F_sweep.txt"
raw_output="${project_dir}/results/raw/v003_F_sweep.csv"
variants=(
  v003_f_16_16_8_256
  v003_f_16_16_16_256
  v003_f_16_16_32_256
  v003_f_32_32_8_256
  v003_f_32_32_16_256
  v003_f_32_32_32_256
  v003_f_64_64_8_256
  v003_f_64_64_16_256
  v003_f_64_64_32_256
  v003_f_128_128_8_256
  v003_f_128_128_16_256
  v003_f_128_128_32_256
)

mkdir -p "$(dirname "${correctness_output}")" "$(dirname "${raw_output}")"

{
  for variant in "${variants[@]}"; do
    "${project_dir}/build/tests/gemm_correctness_test" "${variant}"
  done
} | tee "${correctness_output}"

# Stabilize the GPU compute clock without retaining the temporary measurement.
warmup_output="${project_dir}/build/v003_F_gpu_warmup.csv"
"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v003_0 --m 8192 --n 8192 --k 8192 \
  --warmup 5 --iterations 1 --no-cublas \
  --output "${warmup_output}" >/dev/null
rm -f "${warmup_output}"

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

# Append v003.0 and cuBLAS under the same method for screening comparisons.
"${project_dir}/build/benchmark/gemm_benchmark" \
  --kernel v003_0 \
  --shapes "${shapes}" \
  --warmup 2 --iterations 5 --append \
  --output "${raw_output}"
