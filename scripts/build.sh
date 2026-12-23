#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
arch="${GEMM_CUDA_ARCHITECTURES:-80}"
mkdir -p "${project_dir}/build/.ccache-tmp"
export CCACHE_TEMPDIR="${project_dir}/build/.ccache-tmp"
cmake -S "${project_dir}" -B "${project_dir}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON \
  -DGEMM_CUDA_ARCHITECTURES="${arch}"
cmake --build "${project_dir}/build" --parallel
