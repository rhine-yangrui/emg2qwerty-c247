"""RQ4 figure and table from results/sampling-rate.csv (runs from the repo root, CPU only).

Usage:
    python scripts/rq4/plot_rq4.py              # writes results/sampling-rate.{pdf,png}, prints the table
    python scripts/rq4/plot_rq4.py --out DIR

Left: greedy CER vs EMG sampling rate, mean +/- sample std over seeds (dots = single seeds).
Right: greedy vs beam + 6-gram LM at 2000 and 250 Hz (seed 1501, LM params fixed at (2, 2)).
The figure shows the runs without frequency masking; runs with the default masking are only printed.
Colours and axis style follow scripts/export_curves.py.
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e6e5e0"
RATES = (250, 500, 1000, 2000)


def style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def load(path: Path):
    """Returns (runs without frequency masking, runs with it, model stats).

    Runs are {decoder: {fs: {seed: (val CER, test CER)}}}, stats are {fs: (params_M, MFLOPs_per_s)}.
    """
    runs: dict = defaultdict(lambda: defaultdict(dict))
    masked: dict = defaultdict(lambda: defaultdict(dict))
    stats = {}
    for r in csv.DictReader(path.open(encoding="utf-8")):
        tag = r["exp_name"].rsplit("_fs", 1)[1]  # "500" or "2000_nofm"
        fs = int(tag.removesuffix("_nofm"))
        dec = "lm" if "LM" in r["decoder"] else "greedy"
        group = masked if fs >= 1000 and not tag.endswith("_nofm") else runs
        group[dec][fs][int(r["seed"])] = (float(r["best_val_CER"]), float(r["test_CER"]))
        stats[fs] = (r["params_M"], r["MFLOPs_per_s"])
    return runs, masked, stats


def print_table(title: str, runs: dict, stats: dict) -> None:
    g = runs["greedy"]
    print(title)
    print(f"{'fs (Hz)':>8} {'n':>2} {'val CER':>14} {'test CER':>14} {'params M':>9} {'MFLOPs/s':>9}")
    for fs in sorted(g, reverse=True):
        (vm, vs, n), (tm, ts, _) = summarize(g[fs], 0), summarize(g[fs], 1)
        print(f"{fs:>8} {n:>2} {vm:>7.2f} ± {vs:4.2f} {tm:>7.2f} ± {ts:4.2f} {stats[fs][0]:>9} {stats[fs][1]:>9}")
    for fs in sorted(runs["lm"], reverse=True):
        for seed, (v, t) in sorted(runs["lm"][fs].items()):
            gv, gt = g[fs][seed]
            print(f"{fs:>8} Hz seed {seed}: greedy val/test {gv:.2f}/{gt:.2f} -> beam+LM {v:.2f}/{t:.2f}")


def summarize(seeds: dict, i: int) -> tuple[float, float, int]:
    v = [x[i] for x in seeds.values()]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), len(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=REPO / "results/sampling-rate.csv", type=Path)
    ap.add_argument("--out", default=REPO / "results", type=Path)
    args = ap.parse_args()
    runs, masked, stats = load(args.csv)
    g = runs["greedy"]
    print_table("Without frequency masking:", runs, stats)
    print_table("With the default frequency masking:", masked, stats)

    fig, (ax, ax_lm) = plt.subplots(1, 2, figsize=(7.5, 3.0), gridspec_kw={"width_ratios": [1.6, 1]})
    rates = [fs for fs in RATES if fs in g]
    for i, label, color, dx in ((1, "test", BLUE, 1.0), (0, "val", ORANGE, 1.0)):
        m = [summarize(g[fs], i) for fs in rates]
        for fs in rates:  # single seeds, light
            ax.scatter([fs * dx] * len(g[fs]), [x[i] for x in g[fs].values()], s=10, color=color,
                       alpha=0.35, linewidths=0, zorder=2)
        ax.errorbar(rates, [x[0] for x in m], yerr=[x[1] for x in m], color=color, linewidth=1.8,
                    marker="o", markersize=4, capsize=3, zorder=3)
        ax.annotate(f"{label} (n={m[-1][2]})", xy=(rates[-1], m[-1][0]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(rates, [str(fs) for fs in rates])
    ax.minorticks_off()
    ax.set_xlim(rates[0] / 1.25, rates[-1] * 1.9)
    style(ax, "EMG sampling rate (Hz)", "greedy CER (%)")

    lm = runs["lm"]
    ends = [fs for fs in (2000, 250) if fs in lm]
    for fs, color in zip(ends, (BLUE, AQUA)):
        seed = min(lm[fs])
        y = [g[fs][seed][1], lm[fs][seed][1]]
        ax_lm.plot([0, 1], y, "-o", color=color, linewidth=1.8, markersize=4)
        ax_lm.annotate(f"{fs} Hz", xy=(1, y[1]), xytext=(8, 0), textcoords="offset points",
                       va="center", fontsize=8, color=INK)
    if len(ends) == 2:
        s = min(lm[2000])
        gap_g = g[250][s][1] - g[2000][s][1]
        gap_lm = lm[250][s][1] - lm[2000][s][1]
        ax_lm.set_title(f"250 vs 2000 Hz gap: {gap_g:.1f} → {gap_lm:.1f} points", fontsize=8, color=MUTED)
    ax_lm.set_xticks([0, 1], ["greedy", "beam + LM"])
    ax_lm.set_xlim(-0.3, 1.6)
    style(ax_lm, "decoder (seed 1501)", "test CER (%)")

    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out / f"sampling-rate.{ext}", dpi=200)
    print(f"wrote {args.out / 'sampling-rate'}.{{pdf,png}}")


if __name__ == "__main__":
    main()
