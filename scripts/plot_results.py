#!/usr/bin/env python3
"""Reproduce five static figures from the public CSVs, without a CUDA installation."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np

from results_data import MAIN, ROOT, read_profiles, read_suites, refresh_sweep, relative


OUT = ROOT / "results/figures"
INK, MUTED, GRID, TEAL, ORANGE = "#172B46", "#52687D", "#DBE4ED", "#007D74", "#C75022"
COLORS = ["#94a6b7", "#6C7DB6", "#BF8C22", "#A45583",
          "#3B8CAA", "#6651AE", "#D76229", TEAL, INK]
NAMES = ["v000"] + [k.replace("_", ".") for k in MAIN[1:]] + ["cuBLAS"]
FONTS = {f.name for f in font_manager.fontManager.ttflist}
CJK = next((f for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei",
                        "PingFang SC") if f in FONTS), None)
plt.rcParams.update({
    "font.family": CJK or "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": GRID, "axes.titleweight": "bold", "axes.titlepad": 12,
    "axes.labelcolor": MUTED, "axes.axisbelow": True, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.unicode_minus": False,
})


def page(height, number, title, chinese, note):
    fig = plt.figure(figsize=(14, height), facecolor="white")
    fig.text(.045, 1 - .36 / height, f"{number}    /    FP32 GEMM", color=TEAL,
             fontsize=10, weight="bold")
    fig.text(.955, 1 - .36 / height, chinese if CJK else "CUDA   /   SGEMM",
             ha="right", color=MUTED, fontsize=11)
    fig.text(.045, 1 - .82 / height, title, weight="bold", fontsize=19)
    fig.text(.045, .20 / height, note, color=MUTED, fontsize=9)
    return fig


def save(fig, filename):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / filename, dpi=300)
    plt.close(fig)


def evolution(square, ncu):
    fig = page(6.4, "01", "Eight stages of FP32 matrix multiplication", "方阵吞吐与相对性能",
               "40 square shapes   /   5 warmups + 20 timed calls   /   Logarithmic x-axis on the right. "
               "Vertical lines mark v007.F dispatch cutoffs.")
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.065, right=.966, bottom=.19, top=.69, wspace=.17)
    for ax, data in ((left, square), (right, relative(square))):
        for i, key in enumerate(MAIN + ["cublas"]):
            ax.plot(data.index.to_numpy(), data[key].to_numpy(), label=NAMES[i], color=COLORS[i], marker="o",
                    lw=2.5 if i == 7 else 1.4, ms=3.5 if i == 7 else 2.5,
                    ls="--" if i == 8 else "-", zorder=10 if i == 7 else 3)
        ax.grid(axis="y")
        ax.set_xlabel("M = N = K", labelpad=8)
    left.set_title("Throughput  /  TFLOP/s", loc="left")
    left.set_xlim(-50, 8280)
    left.set_xticks(np.arange(0, 8193, 1024))
    left.set_ylim(0, 21)
    left.set_yticks([0, 4, 8, 12, 16, 20])
    left.axhline(19.5, color=MUTED, ls=":", lw=1.5)
    left.text(100, 18, "A100 FP32 peak  19.5", color=MUTED, fontsize=9)
    right.set_title("Throughput relative to cuBLAS", loc="left")
    right.set_xscale("log", base=2)
    ticks = 2 ** np.arange(6, 14)
    right.set_xticks(ticks)
    right.set_xticklabels(ticks)
    right.set_xlim(60, 8600)
    high = max(160, 20 * np.ceil(relative(square)[MAIN].max().max() / 20) + 20)
    right.set_ylim(0, high)
    right.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    cutoffs = ncu.index[ncu.configuration != ncu.configuration.shift(-1)][:-1]
    for x in cutoffs:
        right.axvline(x, color="#ABBCCD", ls="--", lw=1)
        right.text(x, .96, str(x), transform=right.get_xaxis_transform(),
                   ha="center", va="top", fontsize=8, color=MUTED, backgroundcolor="white")
    fig.legend(*left.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .85), ncol=9, columnspacing=1.6)
    save(fig, "01_evolution_tflops_curves.png")


def ladder(square):
    pct = relative(square)[MAIN]
    fig = page(6.1, "02", "How much did each stage gain?", "各版本相对 cuBLAS 的平均吞吐",
               "Each shape counts once. Changes in percentage points (pp) compare consecutive "
               "versions on all 40 shapes, including dispatch changes.")
    ax = fig.subplots()
    fig.subplots_adjust(left=.07, right=.967, bottom=.18, top=.77)
    x = np.arange(len(MAIN))
    for series, offset, color, label in [
        (pct.mean(), -.19, TEAL, "All 40 shapes"),
        (pct.loc[1280:].mean(), .19, "#8395C9", "30 large shapes (M >= 1280)"),
    ]:
        ax.bar(x + offset, series, .35, color=color, label=label)
        for i, value in enumerate(series):
            ax.text(i + offset, value + 1.4, f"{value:.2f}", ha="center", color=INK, fontsize=9)
    ax.axhline(100, ls="--", lw=1, color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{name}\n{delta:+.2f} pp" if i else f"{name}\nbaseline"
                        for i, (name, delta) in enumerate(zip(NAMES, pct.mean().diff()))])
    ax.tick_params(axis="x", pad=9)
    ax.set_ylim(0, max(110, pct.mean().max() + 12))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="y")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(-.01, 1.13))
    save(fig, "02_optimization_ladder.png")


def heatmap(sweep, ncu):
    fig = page(6.8, "03", "Which tile does v007.F select?", "分块参数扫描与实际分发",
               "Original parameter sweep   /   BlockSize = 256   /   Each cell is a percentage "
               "of the sweep's own cuBLAS run. Red outlines show the deployed policy.")
    ax = fig.subplots()
    fig.subplots_adjust(left=.15, right=.945, top=.8, bottom=.18)
    cmap = LinearSegmentedColormap.from_list(
        "tiles", ["#F3F4EE", "#AADCD3", "#328FA0", "#154470", "#11203A"])
    sizes = [64, 128, 256, 384, 512, 768, 1024, 1280, 2048, 3072, 3840, 4096, 5120, 6144, 7168, 8192]
    values = sweep.loc[sizes].T
    image = ax.imshow(values, cmap=cmap, vmin=0, vmax=150, aspect="auto")
    for j, size in enumerate(sizes):
        for i, value in enumerate(values[size]):
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if value >= 74 else INK)
        selected = values.index.get_loc(ncu.loc[size, "configuration"])
        ax.add_patch(Rectangle((j - .47, selected - .46), .94, .92,
                               fill=False, edgecolor="#F04438", lw=2))
    ax.set_xticks(np.arange(len(sizes)))
    ax.set_xticklabels(sizes, fontsize=9)
    ax.set_yticks(np.arange(len(values)))
    ax.set_yticklabels([s.rsplit("/", 1)[0].replace("/", " × ") for s in values.index])
    ax.set_xlabel("M = N = K", labelpad=9)
    ax.set_title("BM × BN × BK    /    selected sizes", loc="left")
    bar = fig.colorbar(image, ax=ax, pad=.018, fraction=.03, format=PercentFormatter(100, 0))
    bar.outline.set_visible(False)
    save(fig, "03_v007_tile_sweep_heatmap.png")


def diagnostics(ncu):
    fig = page(6.2, "04", "What limits the v007.F compute path?", "v008.0 微架构诊断",
               "Nsight Compute   /   40 square shapes   /   Six warp stall reasons per issued "
               "instruction   /   Store share uses all bank conflicts.")
    util, stalls, shared = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.15, 1, 1]})
    fig.subplots_adjust(left=.058, right=.967, top=.76, bottom=.24, wspace=.24)
    for ax in (util, stalls, shared):
        ax.grid(axis="y")
    for ax in (util, shared):
        ax.set_xlim(0, 8300)
        ax.set_xticks([0, 2048, 4096, 6144, 8192])
        ax.set_xlabel("M = N = K", labelpad=8)
        ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
    util.set_title("Compute and memory", loc="left")
    for col, name, color in [
        ("fma_pct", "FMA pipe", TEAL), ("l1_pct", "L1TEX", "#5167AD"),
        ("dram_pct", "DRAM", ORANGE), ("occupancy_pct", "Occupancy", "#9166A1")
    ]:
        util.plot(ncu.index.to_numpy(), ncu[col].to_numpy(), color=color, lw=2, label=name)
    util.set_ylim(0, 100)
    util.legend(loc="upper left", ncol=2, fontsize=8.8, bbox_to_anchor=(-.03, -.17))

    stalls.set_title("Stalls by tile    /    cycles", loc="left")
    groups = ncu.groupby("configuration", sort=False)
    base = np.zeros(groups.ngroups)
    x = np.arange(groups.ngroups)
    for field, label, color in [
        ("math", "Math", TEAL), ("wait", "Wait", "#83C5BE"), ("barrier", "Barrier", "#E5AD52"),
        ("long_scoreboard", "Long SB", "#5668A5"), ("short_scoreboard", "Short SB", "#A4B6DC"),
        ("mio", "MIO", ORANGE)
    ]:
        height = groups["stall_" + field].mean().to_numpy()
        stalls.bar(x, height, bottom=base, label=label, color=color, width=.68)
        base += height
    stalls.set_xticks(x)
    stalls.set_xticklabels([f"{c.split('/')[0]}²\nK{c.split('/')[2]}" for c in groups.groups])
    stalls.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3,
                  columnspacing=1, handlelength=1, fontsize=8.6)

    shared.set_title("Shared memory", loc="left")
    store = ncu.shared_store_conflict_share_pct
    shared.plot(ncu.index.to_numpy(), store.to_numpy(), color=ORANGE, label="Store share of conflicts", lw=2)
    shared.plot(ncu.index.to_numpy(), ncu.excess_shared_wavefront_pct.to_numpy(), color=TEAL,
                label="Extra wavefronts / total", marker=".", ms=4, lw=1.6)
    shared.text(.06, .82, f"Stores  {store.min():.2f}–{store.max():.2f}%", color=ORANGE,
                transform=shared.transAxes)
    shared.set_ylim(0, 106)
    shared.legend(loc="upper left", bbox_to_anchor=(-.03, -.17), fontsize=8.8)
    save(fig, "04_ncu_microarch_diagnostics.png")


def generalization(rect, edge):
    fig = page(7, "05", "Beyond aligned square matrices", "非方阵与边界尺寸",
               "Row-major FP32, packed strides   /   Each bar uses cuBLAS at the same shape. "
               "Changing dimensions also changes tile counts, padding work and memory alignment.")
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.165, right=.95, top=.728, bottom=.135, wspace=.48)
    for ax, title, subtitle in (
        (left, "Rectangular and projection shapes", "v007.F   /   orange: small M"),
        (right, "Aligned and adjacent shapes", "v007.F   /   orange: safe B path")
    ):
        ax.text(0, 1.103, title, weight="bold", fontsize=12, transform=ax.transAxes)
        ax.text(0, 1.038, subtitle, color=MUTED, fontsize=9, transform=ax.transAxes)
    for ax, frame in ((left, rect), (right, edge)):
        labels = [f"{m} × {n} × {k}" if m != n or n != k else f"{m}³"
                  for m, n, k in frame.index]
        x = np.arange(len(frame))
        ratio = relative(frame)
        ax.set_yticks(x)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlim(0, max(120, ratio[["v006_F", "v007_F"]].max().max() + 6))
        ax.set_ylim(len(x) - .4, -.6)
        ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.axvline(100, ls="--", lw=1, color=MUTED)
        ax.grid(axis="x")
        if ax is left:
            ax.barh(x, ratio.v007_F, height=.62, color=[TEAL] * 8 + [ORANGE] * 4)
            for i in (3.5, 7.5):
                ax.axhline(i, color=GRID, lw=1)
        else:
            # For these packed B matrices the three references are exactly divisible.
            aligned = [n % (128 if max(m, n, k) > 3840 else 64) == 0 and k % 16 == 0
                       for m, n, k in frame.index]
            ax.barh(x, ratio.v007_F, height=.62, color=[TEAL if a else ORANGE for a in aligned])
            for i in (2.5, 5.5):
                ax.axhline(i, color=GRID, lw=1)
        ax.scatter(ratio.v006_F, x, marker="D", s=19, color=INK, edgecolor="white", lw=.6, zorder=3)
        for i, v in enumerate(ratio.v007_F):
            ax.text(1.02, i, f"{v:.1f}%", fontsize=9, va="center", transform=ax.get_yaxis_transform())
    fig.text(.95, .888, "◆   v006.F     /     bars and labels: v007.F", ha="right", fontsize=10)
    save(fig, "05_generalization_and_edge.png")


def statistics(square, repeats):
    pct = relative(square)
    print("Mean % of cuBLAS by shape, population standard deviation in percentage points")
    print("kernel        all40    std    large30  TFLOP/s(large)   peak")
    for name in MAIN:
        large = square.loc[1280:, name]
        print(f"{name:12} {pct[name].mean():6.2f} {pct[name].std(ddof=0):6.2f} "
              f"{pct.loc[1280:, name].mean():9.2f} {large.mean():11.3f} {square[name].max():11.3f}")
    print("\nv007.F by size          n    mean  median     std     min     max")
    for label, lo, hi in [("all", 64, 8192), ("small", 64, 256), ("transition", 384, 1152),
                          ("large", 1280, 8192), ("large w/o 1280", 1408, 8192),
                          ("4096+", 4096, 8192)]:
        p = pct.loc[lo:hi, "v007_F"]
        print(f"{label:21} {len(p):3d} {p.mean():7.2f} {p.median():7.2f} "
              f"{p.std(ddof=0):7.2f} {p.min():7.2f} {p.max():7.2f}")
    print("\nFive rounds per size     v007.F CV (%)    cuBLAS CV (%)    relative std (pp)")
    for size, group in repeats.groupby(level="m"):
        cv = group.std(ddof=0) / group.mean() * 100
        print(f"{size:17} {cv.v007_F:17.2f} {cv.cublas:16.2f} "
              f"{relative(group).v007_F.std(ddof=0):19.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-sweep", action="store_true",
                        help="recreate the compact heatmap input from results/raw/v007_F_sweep.csv")
    args = parser.parse_args()
    square, rect, edge, repeats = read_suites()
    if args.refresh_sweep:
        refresh_sweep()
    sweep, ncu = read_profiles(square.index)
    statistics(square, repeats)
    evolution(square, ncu)
    ladder(square)
    heatmap(sweep, ncu)
    diagnostics(ncu)
    generalization(rect, edge)
    print("Saved five plots in results/figures/")


if __name__ == "__main__":
    main()
