"""RQ4 tables and figure (runs from the repo root, CPU only).

Usage:
    python scripts/rq4/plot_rq4.py      # prints the tables, writes figures/sampling_rate.{pdf,png}

Reads results/sampling-rate.csv and results/sampling-rate-analysis.json (from scripts/rq4/analyze_rq4.py).
(a) CER vs sampling rate, greedy and beam + 6-gram LM, test (solid) and validation (dashed): mean +/- sample std.
(b) cumulative EMG power over frequency; the markers show what each sampling rate keeps (its Nyquist frequency).
Colours and axis style follow scripts/export_curves.py.
"""

from __future__ import annotations

import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e6e5e0"
RATES = (2000, 1000, 500, 250)


def load_runs() -> tuple[dict, dict]:
    """Returns (runs without frequency masking, runs with it) as {(decoder, fs): [(val CER, test CER), ...]}."""
    runs, masked = defaultdict(list), defaultdict(list)
    for r in csv.DictReader((REPO / "results/sampling-rate.csv").open(encoding="utf-8")):
        tag = r["exp_name"].rsplit("_fs", 1)[1]  # "500" or "2000_nofm"
        fs = int(tag.removesuffix("_nofm"))
        group = masked if fs >= 1000 and not tag.endswith("_nofm") else runs
        decoder = "lm" if "LM" in r["decoder"] else "greedy"
        group[decoder, fs].append((float(r["best_val_CER"]), float(r["test_CER"])))
    return runs, masked


def mean_std(values: list[float]) -> str:
    return f"{st.mean(values):.2f} ± {st.stdev(values):.2f}" if len(values) > 1 else f"{values[0]:.2f} (n=1)"


def print_table(title: str, runs: dict) -> None:
    print(f"\n{title}\n{'fs (Hz)':>8} {'val greedy':>15} {'test greedy':>15} {'val LM':>15} {'test LM':>15}")
    for fs in RATES:
        if not runs["greedy", fs]:
            continue
        cells = [mean_std([x[i] for x in runs[d, fs]]) if runs[d, fs] else "-" for d in ("greedy", "lm") for i in (0, 1)]
        print(f"{fs:>8} " + " ".join(f"{c:>15}" for c in cells))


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


def main() -> None:
    runs, masked = load_runs()
    analysis = json.loads((REPO / "results/sampling-rate-analysis.json").read_text(encoding="utf-8"))
    print_table("Without frequency masking:", runs)
    print_table("With the default frequency masking:", masked)
    print("\nGreedy test errors per 100 characters, mean over seeds:")
    for fs, errs in analysis["errors_per_100_chars"].items():
        print(f"{fs:>8} " + "  ".join(f"{k} {st.mean(v):.2f}" for k, v in errs.items()))
    print("Share of EMG power below the Nyquist frequency:", analysis["power_share_below_nyquist"])

    fig, (ax, ax_p) = plt.subplots(1, 2, figsize=(7.5, 3.0), gridspec_kw={"width_ratios": [1.3, 1]})
    x = RATES[::-1]
    for decoder, label, color in (("greedy", "greedy", BLUE), ("lm", "LM", ORANGE)):
        for i, split, line, face in ((1, "test", "-", color), (0, "val", "--", "white")):
            cer = {fs: [run[i] for run in runs[decoder, fs]] for fs in x}
            ax.errorbar(x, [st.mean(cer[fs]) for fs in x], yerr=[st.stdev(cer[fs]) for fs in x], color=color,
                        linestyle=line, linewidth=1.6, marker="o", markersize=4.5, markerfacecolor=face, capsize=2.5)
            ax.annotate(f"{label}, {split}", xy=(x[-1], st.mean(cer[x[-1]])), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [str(fs) for fs in x])
    ax.minorticks_off()
    ax.set_xlim(x[0] / 1.25, x[-1] * 2.1)
    ax.set_ylim(6, 18)
    ax.set_title("(a)", loc="left", fontsize=9, color=INK)
    style(ax, "EMG sampling rate (Hz)", "CER (%)")

    f, power = analysis["frequency_hz"], [100 * v for v in analysis["cumulative_power"]]
    ax_p.plot(f, power, color=MUTED, linewidth=1.8, zorder=2)
    for fs in (250, 500, 1000):
        share = 100 * analysis["power_share_below_nyquist"][str(fs)]
        ax_p.plot([fs / 2], [share], "o", color=BLUE, markersize=6, markeredgecolor="white", zorder=3)
        ax_p.annotate(f"{fs} Hz rate: {share:.0f} %", xy=(fs / 2, share), xytext=(8, -9),
                      textcoords="offset points", va="center", fontsize=8, color=INK)
    ax_p.set_xlim(0, 1050)
    ax_p.set_ylim(0, 105)
    ax_p.set_title("(b)", loc="left", fontsize=9, color=INK)
    style(ax_p, "frequency (Hz)", "cumulative EMG power (%)")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(REPO / f"figures/sampling_rate.{ext}", dpi=200)
    print("\nwrote figures/sampling_rate.{pdf,png}")


if __name__ == "__main__":
    main()
