"""RQ5 figures from results/channels.csv (greedy rows only); runs anywhere (no logs needed).

    python scripts/plot_channels.py            # -> figures/channels.{pdf,png}
    python scripts/plot_channels.py --table    # also print the README tables (seed mean +- std)

(a) test CER vs. total electrodes: both hands with k = 1..16 evenly spaced electrodes per band
    (mean over seeds, dots = seeds), one hand with all 16, and the coverage controls
    (contiguous block / shifted subset) where present.
(b) test CER split by the hand that types each key (scripts/channel_analysis.py), seed means.
channels_pairs: 2 electrodes per band, evenly spaced pair (s, s+8) for s = 0..7 (setting both2s<s>).
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
# Same validated categorical slots and inks as export_curves.py.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e6e5e0"
NEUTRAL = "#9a9890"  # "space": not a hand, so not a series hue
plt.rcParams.update({"font.size": 8})


def style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def load(decoder: str = "ctc_greedy", col: str = "test_CER"):
    cer, by_hand = defaultdict(list), defaultdict(lambda: defaultdict(list))
    with (REPO / "results" / "channels.csv").open() as f:
        for r in csv.DictReader(f):
            if r["decoder"] != decoder:
                continue
            setting = re.match(r"ch_(.+?)_\d+ep_s\d+", r["exp_name"]).group(1)
            cer[setting].append(float(r[col]))
            for h, v in re.findall(r"(left|right|space) ([0-9.]+) \(n=", r["notes"]):
                by_hand[setting][h].append(float(v))
    return cer, by_hand


def fmt(v: list[float]) -> str:
    if not v:
        return "–"
    return f"{np.mean(v):.2f} ± {np.std(v):.2f} (n={len(v)})" if len(v) > 1 else f"{v[0]:.2f}"


def table() -> None:
    """Markdown rows for the README: greedy val/test (seed mean ± std), beam+LM test, test CER by key hand."""
    val, _ = load(col="best_val_CER")
    test, hand = load()
    lm, _ = load(decoder="ctc_beam+6gramLM")
    print("| setting | val CER | test CER | test beam+LM | left-hand keys | right-hand keys | space |")
    print("|---|---|---|---|---|---|---|")
    for s in sorted(test, key=lambda s: (not s.startswith("both"), -int(re.sub(r"\D.*", "", s[4:]) or 0)
                                         if s.startswith("both") else 0, s)):
        print(f"| {s} | {fmt(val[s])} | {fmt(test[s])} | {fmt(lm.get(s, []))} | "
              + " | ".join(f"{np.mean(hand[s][h]):.1f}" if hand[s][h] else "–" for h in ("left", "right", "space"))
              + " |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    if ap.parse_args().table:
        table()
    cer, by_hand = load()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.6, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})

    # (a) CER vs. total electrodes
    ks = [k for k in (1, 2, 4, 8, 16) if f"both{k}" in cer]
    xs = [2 * k for k in ks]
    means = [np.mean(cer[f"both{k}"]) for k in ks]
    stds = [np.std(cer[f"both{k}"]) if len(cer[f"both{k}"]) > 1 else 0 for k in ks]
    ax.errorbar(xs, means, yerr=stds, color=BLUE, linewidth=2, marker="o", markersize=6,
                capsize=3, zorder=3, label="both hands, evenly spaced")
    for x, k in zip(xs, ks):
        vals = cer[f"both{k}"]
        ax.scatter([x] * len(vals), vals, s=10, color=BLUE, alpha=0.45, zorder=2, linewidths=0)
        ax.annotate(f"{np.mean(vals):.1f}", (x, np.mean(vals)), xytext=(5, 5), textcoords="offset points",
                    fontsize=7.5, color=INK)
    single = {s: np.mean(cer[s]) for s in ("left", "right") if s in cer}
    for setting, color, label in (("left", ORANGE, "left wrist only"), ("right", AQUA, "right wrist only")):
        if setting in single:
            m = single[setting]
            ax.scatter([16], [m], s=60, marker="D", color=color, edgecolors="white", linewidths=1.5, zorder=4,
                       label=label)
            other = [v for k, v in single.items() if k != setting]
            dy = 0 if not other else (5 if m >= other[0] else -5)
            ax.annotate(f"{label} {m:.1f}", (16, m), xytext=(-9, dy), textcoords="offset points",
                        fontsize=7.5, color=INK, ha="right", va="center")
    # contiguous-block controls only; shifted subsets (incl. the 2/band pair sweep) are in channels_pairs
    controls = [(s, re.match(r"both(\d+)(c?)(?:s(\d+))?$", s)) for s in cer if re.match(r"both\d+cs?\d*$", s)]
    for s, m in controls:
        k, contiguous, start = int(m.group(1)), m.group(2), m.group(3)
        text = "contiguous" if contiguous else f"shifted (start {start})"
        mk = "s" if contiguous else "^"
        y = np.mean(cer[s])
        ax.scatter([2 * k], [y], s=40, marker=mk, facecolors="white", edgecolors=BLUE, linewidths=1.5, zorder=4)
        right = k >= 4  # the line falls steeply left of 8 electrodes: label into the empty side
        ax.annotate(f"{k}/band {text} {y:.1f}", (2 * k, y), xytext=(7 if right else -7, 0),
                    textcoords="offset points", fontsize=7, color=MUTED, ha="left" if right else "right",
                    va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32])
    ax.set_xticklabels(["2\n(1/band)", "4\n(2)", "8\n(4)", "16\n(8)", "32\n(16)"])
    top = max([*means, *single.values(), *(np.mean(cer[s]) for s, _ in controls)])
    ax.set_ylim(0, top * 1.15)
    ax.set_xlim(1.6, 40)
    style(ax, "electrodes in total (per band)", "test CER % (greedy)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", labelcolor=INK)
    ax.set_title("(a) electrode count", fontsize=9, color=INK, loc="left")

    # (b) error by key hand
    models = [(s, lbl) for s, lbl in (("both16", "both wrists"), ("left", "left wrist"), ("right", "right wrist"))
              if s in by_hand]
    groups = [("left", "left-hand keys", ORANGE), ("right", "right-hand keys", AQUA), ("space", "space", NEUTRAL)]
    w = 0.26
    for gi, (h, lbl, color) in enumerate(groups):
        vals = [np.mean(by_hand[s][h]) if by_hand[s][h] else np.nan for s, _ in models]
        pos = np.arange(len(models)) + (gi - 1) * w
        bars = bx.bar(pos, vals, width=w - 0.03, color=color, label=lbl, zorder=3)
        for b, v in zip(bars, vals):
            bx.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=7, color=INK)
    bx.set_xticks(np.arange(len(models)))
    bx.set_xticklabels([lbl for _, lbl in models])
    bx.set_ylim(0, 105)
    style(bx, "", "test CER % on those keys")
    bx.legend(frameon=False, fontsize=7.5, loc="upper center", labelcolor=INK, ncol=3, bbox_to_anchor=(0.5, 1.02))
    bx.set_title("(b) errors by the hand that types the key", fontsize=9, color=INK, loc="left")

    fig.tight_layout()
    out = REPO / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"channels.{ext}", dpi=200)
    print(f"wrote {out}/channels.{{pdf,png}}")
    pairs(cer, out)


def pairs(cer: dict[str, list[float]], out: Path) -> None:
    """2 electrodes per band: which pair (s, s+8) is kept."""
    starts = [s for s in range(8) if (f"both2s{s}" if s else "both2") in cer]
    if len(starts) < 3:
        return
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for ref, label in (("both4", "4/band evenly spaced"), ("both16", "all 16/band")):
        if ref in cer:
            y = np.mean(cer[ref])
            ax.axhline(y, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
            ax.annotate(f"{label} {y:.1f}", (7.45, y), xytext=(0, 3), textcoords="offset points", ha="right",
                        va="bottom", fontsize=7, color=MUTED)
    for s in starts:
        vals = cer[f"both2s{s}" if s else "both2"]
        m = np.mean(vals)
        ax.scatter([s] * len(vals), vals, s=12, color=BLUE, alpha=0.45, linewidths=0, zorder=2)
        ax.scatter([s], [m], s=45, color=BLUE, edgecolors="white", linewidths=1.5, zorder=3)
        ax.annotate(f"{m:.1f}", (s, m), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7,
                    color=INK)
    ax.set_xticks(range(8))
    ax.set_xticklabels([f"{s},{s + 8}" for s in range(8)])
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(0, max(np.mean(cer[f"both2s{s}" if s else "both2"]) for s in starts) * 1.2)
    style(ax, "electrodes kept on each band (index i, i+8)", "test CER % (greedy)")
    ax.set_title("2 electrodes per band: which pair", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"channels_pairs.{ext}", dpi=200)
    print(f"wrote {out}/channels_pairs.{{pdf,png}}")


if __name__ == "__main__":
    main()
