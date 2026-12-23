#!/usr/bin/env python3
"""Extract a compact, comparable metric table from v008.0 NCU raw CSVs."""

from __future__ import annotations

import csv
import math
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_DIR / "results" / "ncu" / "v008_0"
SHAPES = PROJECT_DIR / "benchmark" / "shapes" / "square_40.txt"
OUTPUT = PROJECT_DIR / "results" / "raw" / "v008_0_ncu.csv"

METRICS = {
    "duration": "gpu__time_duration.avg",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "fma_pct": "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed",
    "lsu_pct": "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed",
    "l1_pct": "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "eligible_warps": "smsp__warps_eligible.avg.per_cycle_active",
    "registers_per_thread": "launch__registers_per_thread",
    "dynamic_smem_kb": "launch__shared_mem_per_block_dynamic",
    "waves_per_sm": "launch__waves_per_multiprocessor",
    "shared_bank_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "shared_store_bank_conflicts": (
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"
    ),
    "shared_wavefronts": "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
    "excess_shared_wavefronts": "derived__memory_l1_wavefronts_shared_excessive",
    "instructions": "smsp__inst_executed.sum",
    "branch_instructions": "smsp__inst_executed_op_branch.sum",
    "local_loads": "smsp__sass_inst_executed_op_local_ld.sum",
    "local_stores": "smsp__sass_inst_executed_op_local_st.sum",
    "divergent_branches": "smsp__sass_branch_targets_threads_divergent.sum",
    "stall_math": (
        "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio"
    ),
    "stall_wait": "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
    "stall_barrier": (
        "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"
    ),
    "stall_long_scoreboard": (
        "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
    ),
    "stall_short_scoreboard": (
        "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"
    ),
    "stall_mio": (
        "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio"
    ),
}

TIME_TO_MS = {"ns": 1.0e-6, "us": 1.0e-3, "ms": 1.0, "s": 1.0e3}


def number(value: str) -> float:
    try:
        return float(value.replace(",", "").strip())
    except ValueError:
        return math.nan


def dispatch(size: int) -> str:
    if size <= 128:
        return "16/16/32/256"
    if size <= 256:
        return "32/32/32/256"
    if size <= 384:
        return "32/32/16/256"
    if size <= 3840:
        return "64/64/16/256"
    return "128/128/16/256"


def extract(path: Path) -> dict[str, float | int | str]:
    size = int(path.stem.split("x", maxsplit=1)[0])
    with path.open(newline="") as source:
        rows = list(csv.reader(source))
    if len(rows) != 3:
        raise RuntimeError(f"expected header, unit and value rows in {path}")
    indexes = {name: index for index, name in enumerate(rows[0])}
    values = {key: number(rows[2][indexes[metric]]) for key, metric in METRICS.items()}
    duration_unit = rows[1][indexes[METRICS["duration"]]]
    duration_ms = values["duration"] * TIME_TO_MS[duration_unit]
    return {
        "m": size,
        "n": size,
        "k": size,
        "configuration": dispatch(size),
        "duration_ms": duration_ms,
        "derived_tflops": 2.0 * size**3 / (duration_ms / 1.0e3) / 1.0e12,
        "sm_pct": values["sm_pct"],
        "fma_pct": values["fma_pct"],
        "lsu_pct": values["lsu_pct"],
        "l1_pct": values["l1_pct"],
        "dram_pct": values["dram_pct"],
        "l2_hit_pct": values["l2_hit_pct"],
        "occupancy_pct": values["occupancy_pct"],
        "eligible_warps_per_cycle": values["eligible_warps"],
        "registers_per_thread": values["registers_per_thread"],
        "dynamic_smem_kb": values["dynamic_smem_kb"],
        "waves_per_sm": values["waves_per_sm"],
        "excess_shared_wavefront_pct": (
            100.0 * values["excess_shared_wavefronts"] / values["shared_wavefronts"]
        ),
        "shared_store_conflict_share_pct": (
            100.0
            * values["shared_store_bank_conflicts"]
            / values["shared_bank_conflicts"]
        ),
        "branch_instruction_pct": (
            100.0 * values["branch_instructions"] / values["instructions"]
        ),
        "local_loads": values["local_loads"],
        "local_stores": values["local_stores"],
        "divergent_branches": values["divergent_branches"],
        "stall_math": values["stall_math"],
        "stall_wait": values["stall_wait"],
        "stall_barrier": values["stall_barrier"],
        "stall_long_scoreboard": values["stall_long_scoreboard"],
        "stall_short_scoreboard": values["stall_short_scoreboard"],
        "stall_mio": values["stall_mio"],
    }


def main() -> None:
    files = [INPUT_DIR / ("x".join(line.split()) + ".csv")
             for line in SHAPES.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if len(set(files)) != 40 or len(files) != 40:
        raise RuntimeError("expected 40 distinct square shapes")
    rows = [extract(path) for path in files]
    for path, row in zip(files, rows):
        if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
            raise RuntimeError(f"missing or invalid NCU metrics in {path}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(OUTPUT)


if __name__ == "__main__":
    main()
