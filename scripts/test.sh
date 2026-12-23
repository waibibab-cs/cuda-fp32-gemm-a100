#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
kernel_name="${1:-v000_naive}"
mkdir -p "${project_dir}/results/correctness"
"${project_dir}/build/tests/gemm_correctness_test" "${kernel_name}" \
  | tee "${project_dir}/results/correctness/${kernel_name}.txt"
