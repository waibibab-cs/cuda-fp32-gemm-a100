#!/usr/bin/env bash
# One Release build, one idle GPU and one set of inputs per shape.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

bench=./build/benchmark/gemm_benchmark
shapes=benchmark/shapes
if [[ ! -x "$bench" ]] || ! grep -qx 'CMAKE_BUILD_TYPE:STRING=Release' build/CMakeCache.txt; then
    echo "Build the Release binaries with ./scripts/build.sh first." >&2
    exit 1
fi

# Pin by UUID so CUDA and nvidia-smi use the same physical device.
devices=$(nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used --format=csv,noheader,nounits)
gpu=$(awk -F ', ' -v requested="${CUDA_VISIBLE_DEVICES-auto}" '
    (requested == "auto" ? $3 ~ /A100/ : requested == $1 || requested == $2) &&
    $4 == "0" && $5 ~ /^[0-9]+$/ && $5 < 128 { print $2; exit }
' <<< "$devices")
if [[ -z "$gpu" ]]; then
    echo "No idle A100. To select one idle GPU, set CUDA_VISIBLE_DEVICES to its index or UUID." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu"
nvidia-smi -i "$gpu" --query-gpu=index,name,utilization.gpu,memory.used --format=csv
check_exclusive() {
    local pids
    pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    if [[ -n "$pids" ]]; then
        echo "GPU in use by another process. Results will not be published." >&2
        exit 1
    fi
}
check_exclusive
ctest --test-dir build --no-tests=error --output-on-failure
check_exclusive

# Stage the entire run before replacing any published table.
work=$(mktemp -d build/milestones.XXXXXXXX)
trap 'rm -f "$work"/*.csv; rmdir "$work"' EXIT
timing=(--warmup 5 --iterations 20)
run_suite() {
    local file=$1 suite=$2
    shift 2
    local args=() kernel
    for kernel in "$@"; do
        args+=(--kernel "$kernel")
    done
    echo "Measuring $suite -> $file"
    "$bench" "${args[@]}" --shapes "$shapes/$suite.txt" "${timing[@]}" \
        --append --output "$work/$file.csv"
    check_exclusive
}

"$bench" --kernel v007_F --m 8192 --n 8192 --k 8192 \
    --warmup 5 --iterations 1 --no-cublas --output "$work/warmup.csv"

run_suite milestones_square_40 square_40 \
    v000_naive v001_0 v001_1 v001_F v002_F v003_F v004_F v005_0 \
    v005_1 v005_F v006_0 v006_1 v006_F v007_0 v007_F
for suite in rectangular llm_shapes; do
    run_suite rectangular_llm "$suite" v000_naive v004_F v006_F v007_F
done
run_suite edge_alignment edge_cases v006_F v007_F

for round in 1 2 3 4 5; do
    run_suite "round_$round" repeatability v007_F
    awk -v round="$round" 'NR == 1 {if (round == 1) print "round," $0; next}
                          {print round "," $0}' "$work/round_$round.csv" >> "$work/repeatability.csv"
done

tables=(milestones_square_40 rectangular_llm edge_alignment repeatability)
expected_rows=(640 60 30 70)
for i in "${!tables[@]}"; do
    table=${tables[i]}
    if (( $(wc -l < "$work/$table.csv") != expected_rows[i] + 1 )); then
        echo "Unexpected record count for $table. Keeping previous tables." >&2
        exit 1
    fi
done
mkdir -p results/summary
for table in "${tables[@]}"; do
    mv "$work/$table.csv" results/summary/
done
echo "All suites complete. Run python3 scripts/plot_results.py to refresh the figures."
