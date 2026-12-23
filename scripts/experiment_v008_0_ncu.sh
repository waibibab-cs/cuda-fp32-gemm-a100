#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
shapes_file="${project_dir}/benchmark/shapes/square_40.txt"
output_dir="${project_dir}/results/ncu/v008_0"
correctness_output="${project_dir}/results/correctness/v008_0.txt"
ncu_bin="${NCU_BIN:-ncu}"

mkdir -p "${output_dir}" "$(dirname "${correctness_output}")"

# Return reports to the calling user if an administrator ran the profiler.
restore_output_ownership() {
  if [[ "${EUID}" -eq 0 && -n "${SUDO_UID:-}" && -n "${SUDO_GID:-}" ]]; then
    chown -R "${SUDO_UID}:${SUDO_GID}" "${output_dir}" "${correctness_output}" 2>/dev/null || true
  fi
}
trap restore_output_ownership EXIT

fixed_kernels=(
  v008_0
  v008_0_fixed_16_16_32_256
  v008_0_fixed_32_32_32_256
  v008_0_fixed_32_32_16_256
  v008_0_fixed_64_64_16_256
  v008_0_fixed_128_128_16_256
)

: > "${correctness_output}"
for kernel in "${fixed_kernels[@]}"; do
  "${project_dir}/build/tests/gemm_correctness_test" "${kernel}" \
    | tee -a "${correctness_output}"
done

status_file="${output_dir}/status.tsv"
if [[ ! -s "${status_file}" ]]; then
  printf 'timestamp\tshape\tstate\treport\n' > "${status_file}"
fi

while read -r m n k extra; do
  [[ -z "${m:-}" || "${m:0:1}" == "#" ]] && continue
  if [[ -n "${extra:-}" ]]; then
    echo "Invalid shape line: ${m} ${n} ${k} ${extra}" >&2
    exit 1
  fi

  shape="${m}x${n}x${k}"
  report_base="${output_dir}/${shape}"
  # Nsight Compute 2026.x writes compressed reports with the .ncu-repz suffix.
  report="${report_base}.ncu-repz"
  csv="${report_base}.csv"
  log="${report_base}.log"

  if [[ -s "${report}" && -s "${csv}" ]]; then
    printf '%s\t%s\tskipped\t%s\n' "$(date --iso-8601=seconds)" "${shape}" "${report}" \
      >> "${status_file}"
    continue
  fi

  printf '%s\t%s\tstarted\t%s\n' "$(date --iso-8601=seconds)" "${shape}" "${report}" \
    >> "${status_file}"

  if "${ncu_bin}" --force-overwrite \
      --kernel-name 'regex:.*gemm_v008_0_kernel.*' --launch-count 1 \
      --section LaunchStats --section Occupancy --section SpeedOfLight \
      --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
      --section MemoryWorkloadAnalysis_Tables --section InstructionStats \
      --section SchedulerStats --section WarpStateStats --section SourceCounters \
      -o "${report_base}" \
      "${project_dir}/build/benchmark/gemm_benchmark" \
      --kernel v008_0 --m "${m}" --n "${n}" --k "${k}" \
      --warmup 0 --iterations 1 --no-cublas \
      --output "${output_dir}/profile_timing.csv" > "${log}" 2>&1; then
    "${ncu_bin}" --import "${report}" --page raw --csv --log-file "${csv}"
    printf '%s\t%s\tcomplete\t%s\n' "$(date --iso-8601=seconds)" "${shape}" "${report}" \
      >> "${status_file}"
  else
    printf '%s\t%s\tfailed\t%s\n' "$(date --iso-8601=seconds)" "${shape}" "${report}" \
      >> "${status_file}"
    exit 1
  fi
done < "${shapes_file}"
