"""Read the published measurements and reject incomplete or mixed benchmark runs."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/summary"
RAW = ROOT / "results/raw"
SHAPES = ROOT / "benchmark/shapes"
MAIN = ["v000_naive"] + [f"v00{i}_F" for i in range(1, 8)]
ABLATIONS = ["v001_0", "v001_1", "v005_0", "v005_1", "v006_0", "v006_1", "v007_0"]
CANDIDATES = [f"{b}/{b}/{k}/256" for b in (16, 32, 64, 128) for k in (8, 16, 32)]
COORDS = ["m", "n", "k"]


def shapes(*files):
    rows = []
    for name in files:
        suite = pd.read_csv(SHAPES / f"{name}.txt", sep=r"\s+", comment="#", names=COORDS)
        rows.extend(suite.itertuples(index=False, name=None))
    return rows


def read_benchmark(path, cases, kernels, repeats=False, timing=(5, 20)):
    df = pd.read_csv(path)
    index = (["round"] if repeats else []) + COORDS
    expected = [(r, *s) for r in range(1, 6) for s in cases] if repeats else cases
    # pivot rejects duplicate measurements rather than silently averaging them.
    wide = df.pivot(index=index, columns="implementation", values="tflops")
    if set(wide.index) != set(expected) or set(wide.columns) != set(kernels + ["cublas"]):
        raise ValueError(f"{path}: wrong shape, round or kernel set")
    if not np.isfinite(wide.values).all() or (wide.values <= 0).any():
        raise ValueError(f"{path}: incomplete or invalid throughput values")
    if (df.warmup != timing[0]).any() or (df.iterations != timing[1]).any():
        raise ValueError(f"{path}: inconsistent timing")
    if not df["dtype"].eq("fp32").all() or not df.layout.eq("row_major").all():
        raise ValueError(f"{path}: expected row-major FP32")
    if not np.allclose(df.tflops, 2e-9 * df.m * df.n * df.k / df.avg_ms, rtol=1e-6):
        raise ValueError(f"{path}: TFLOP/s does not match elapsed time")
    env = df[["gpu_name", "cuda_runtime", "cuda_driver"]].drop_duplicates()
    if len(env) != 1:
        raise ValueError(f"{path}: mixed devices or CUDA versions")
    return wide.reindex(expected), tuple(env.iloc[0])


def read_suites(directory=SUMMARY):
    suites = [
        ("milestones_square_40", shapes("square_40"), MAIN + ABLATIONS),
        ("rectangular_llm", shapes("rectangular", "llm_shapes"), [MAIN[i] for i in (0, 4, 6, 7)]),
        ("edge_alignment", shapes("edge_cases"), MAIN[-2:]),
        ("repeatability", shapes("repeatability"), MAIN[-1:]),
    ]
    frames = []
    environment = None
    for name, cases, kernels in suites:
        table, env = read_benchmark(directory / f"{name}.csv", cases, kernels,
                                    repeats=name == "repeatability")
        if environment is not None and env != environment:
            raise ValueError("All four benchmark suites must use the same GPU and CUDA versions")
        environment = env
        frames.append(table)
    frames[0].index = frames[0].index.get_level_values("m")
    return frames


def relative(table):
    return table.div(table["cublas"], axis=0) * 100


def refresh_sweep():
    """Export ratios only. The original short sweep has its own cuBLAS baseline."""
    names = ["v007_f_" + config.replace("/", "_") for config in CANDIDATES]
    data, _ = read_benchmark(RAW / "v007_F_sweep.csv", shapes("square_40"),
                             names + ["v007_0"], timing=(2, 5))
    table = relative(data)[names]
    table.columns = CANDIDATES
    table.index = table.index.get_level_values("m")
    table.to_csv(SUMMARY / "v007_sweep_pct.csv", float_format="%.6f")


def read_profiles(sizes):
    sweep = pd.read_csv(SUMMARY / "v007_sweep_pct.csv", index_col="m")
    ncu = pd.read_csv(RAW / "v008_0_ncu.csv").set_index("m")
    for table in (sweep, ncu):
        if not table.index.equals(sizes) or not np.isfinite(table.select_dtypes("number")).all().all():
            raise ValueError("Expected one complete profiling row for every square size")
    if list(sweep.columns) != CANDIDATES or not ncu.configuration.isin(CANDIDATES).all():
        raise ValueError("Unexpected tile configuration")
    if not ((ncu.n == sizes) & (ncu.k == sizes)).all():
        raise ValueError("NCU input contains non-square shapes")
    return sweep, ncu
