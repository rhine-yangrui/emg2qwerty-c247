"""RQ5 figures and README tables from results/channels.csv; runs anywhere (no logs needed).

    python scripts/plot_channels.py            # -> figures/channels.{pdf,png}, figures/channels_pairs.{pdf,png}
    python scripts/plot_channels.py --table    # also print the README tables

channels (a): test CER vs. total electrodes. Line: both wrists, k evenly spaced electrodes per band starting at
    electrode 0 (setting both<k>; seed mean, dots = seeds). At k with several placements tested (both<k>s<start>),
    a bar spans the min-max test CER over placements and a ring marks the placement chosen by *val* CER (its test
    CER is plotted; the choice never looks at test). One wrist with all 16, contiguous-block controls.
channels (b): test CER split by the hand that types each key (scripts/channel_analysis.py), seed means.
channels_pairs: 2 electrodes per band, evenly spaced pair (s, s+8), s = 0..7; the val-selected pair is marked.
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
NEUTRAL = "#9a9890"  # "space" and placement ranges: not a series hue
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
    """setting -> list over seeds of `col`; and setting -> hand -> list of per-hand test CER."""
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


def placements(cer: dict, k: int) -> dict[int, str]:
    """Evenly spaced placements tested at k electrodes per band: start -> setting."""
    out = {}
    for s in cer:
        m = re.fullmatch(rf"both{k}(?:s(\d+))?", s)
        if m:
            out[int(m.group(1) or 0)] = s
    return dict(sorted(out.items()))


def val_pick(val: dict, places: dict[int, str]) -> int:
    """Start of the placement with the lowest seed-1501 val CER: every placement has a seed-1501 run, so
    candidates are compared at equal seed count (a 3-seed mean vs. single seeds would favour the latter's
    noise). Selection never uses test."""
    return min(places, key=lambda st: val[places[st]][0])


def sd(v: list[float]) -> float:
    """Sample std over seeds (ddof=1); 0 for a single seed."""
    return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def fmt(v: list[float]) -> str:
    if not v:
        return "–"
    return f"{np.mean(v):.2f} ± {sd(v):.2f} (n={len(v)})" if len(v) > 1 else f"{v[0]:.2f}"


def table() -> None:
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
    for k in (1, 2, 4):
        pl = placements(test, k)
        if len(pl) < 2:
            continue
        step = 16 // k
        pick = val_pick(val, pl)
        print(f"\n{k}/band placements (electrodes start + i*{step}); val-selected: start {pick}")
        print("| electrodes | val CER | test CER |\n|---|---|---|")
        for st, s in pl.items():
            el = ", ".join(str(st + i * step) for i in range(k))
            mark = " **(val pick)**" if st == pick else ""
            print(f"| {el}{mark} | {fmt(val[s])} | {fmt(test[s])} |")
        means = [np.mean(test[s]) for s in pl.values()]
        print(f"range of test CER over placements: {min(means):.2f} – {max(means):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    if ap.parse_args().table:
        table()
    cer, by_hand = load()
    val, _ = load(col="best_val_CER")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})

    # (a) CER vs. total electrodes
    ks = [k for k in (1, 2, 4, 8, 16) if f"both{k}" in cer]
    xs = [2 * k for k in ks]
    means = [np.mean(cer[f"both{k}"]) for k in ks]
    stds = [sd(cer[f"both{k}"]) for k in ks]
    ranged = {k: placements(cer, k) for k in ks if len(placements(cer, k)) > 1}
    for k, pl in ranged.items():  # placement range behind the line
        pm = [np.mean(cer[s]) for s in pl.values()]
        ax.plot([2 * k] * 2, [min(pm), max(pm)], color=NEUTRAL, linewidth=7, alpha=0.35, solid_capstyle="round",
                zorder=1, label="range over placements" if k == min(ranged) else None)
    ax.errorbar(xs, means, yerr=stds, color=BLUE, linewidth=2, marker="o", markersize=6,
                capsize=3, zorder=3, label="both wrists, evenly spaced from electrode 0")
    block_ys = defaultdict(list)  # contiguous-block controls per k, to keep the line's labels clear of theirs
    for s in cer:
        m = re.fullmatch(r"both(\d+)cs?\d*", s)
        if m:
            block_ys[int(m.group(1))].append(np.mean(cer[s]))
    for x, k in zip(xs, ks):
        vals = cer[f"both{k}"]
        y = np.mean(vals)
        ax.scatter([x] * len(vals), vals, s=10, color=BLUE, alpha=0.45, zorder=2, linewidths=0)
        below = any(0 < b - y < 6 for b in block_ys.get(k, []))
        ax.annotate(f"{y:.1f}", (x, y), xytext=(5, -11 if below else 5), textcoords="offset points",
                    fontsize=7.5, color=INK)
    first = True
    for k, pl in ranged.items():
        st = val_pick(val, pl)
        if st == 0:
            continue
        y = np.mean(cer[pl[st]])
        ax.scatter([2 * k], [y], s=55, facecolors="white", edgecolors=BLUE, linewidths=1.8, zorder=4,
                   label="placement chosen on val (test CER)" if first else None)
        first = False
        ax.annotate(f"{y:.1f}", (2 * k, y), xytext=(-7, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=7.5, color=INK)
    single = {s: np.mean(cer[s]) for s in ("left", "right") if s in cer}
    for setting, color, label in (("left", ORANGE, "left wrist only"), ("right", AQUA, "right wrist only")):
        if setting in single:
            m = single[setting]
            ax.scatter([16], [m], s=60, marker="D", color=color, edgecolors="white", linewidths=1.5, zorder=4)
            other = [v for s, v in single.items() if s != setting]
            dy = 0 if not other else (5 if m >= other[0] else -5)
            ax.annotate(f"{label} {m:.1f}", (16, m), xytext=(-9, dy), textcoords="offset points",
                        fontsize=7.5, color=INK, ha="right", va="center")
    # contiguous-block controls (any start); labels of blocks within 1.5 CER of each other are merged
    controls = [(s, int(re.match(r"both(\d+)c", s).group(1))) for s in cer if re.fullmatch(r"both\d+cs?\d*", s)]
    for i, (s, k) in enumerate(sorted(controls, key=lambda c: c[1])):
        ax.scatter([2 * k], [np.mean(cer[s])], s=40, marker="s", facecolors="white", edgecolors=MUTED,
                   linewidths=1.5, zorder=4, label="adjacent electrodes (contiguous block)" if i == 0 else None)
    for k in sorted({k for _, k in controls}):
        ys = sorted(np.mean(cer[s]) for s, kk in controls if kk == k)
        groups = [[ys[0]]]
        for y in ys[1:]:
            (groups[-1].append(y) if y - groups[-1][-1] < 1.5 else groups.append([y]))
        right = k >= 4  # left of 8 electrodes the line and placement ranges are in the way on the right
        for g in groups:
            text = "/".join(f"{y:.1f}" for y in g)
            ax.annotate(text, (2 * k, np.mean(g)), xytext=(7 if right else -7, 0), textcoords="offset points",
                        fontsize=7, color=MUTED, ha="left" if right else "right", va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32])
    ax.set_xticklabels(["2\n(1/band)", "4\n(2)", "8\n(4)", "16\n(8)", "32\n(16)"])
    ax.set_ylim(0, 62)
    ax.set_xlim(1.6, 40)
    style(ax, "electrodes in total (per band)", "test CER % (greedy)")
    ax.legend(frameon=False, fontsize=7, loc="lower left", labelcolor=INK)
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
    pairs(cer, val, out)


def pairs(cer: dict, val: dict, out: Path) -> None:
    """2 electrodes per band: which pair (s, s+8) is kept."""
    pl = placements(cer, 2)
    if len(pl) < 3:
        return
    pick = val_pick(val, pl)
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for ref, label in (("both4", "4/band, from electrode 0"), ("both16", "all 16/band")):
        if ref in cer:
            y = np.mean(cer[ref])
            ax.axhline(y, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
            ax.annotate(f"{label} {y:.1f}", (-0.45, y), xytext=(0, -3), textcoords="offset points", ha="left",
                        va="top", fontsize=7, color=MUTED)
    for st, s in pl.items():
        vals = cer[s]
        m = np.mean(vals)
        ax.scatter([st] * len(vals), vals, s=12, color=BLUE, alpha=0.45, linewidths=0, zorder=2)
        ax.scatter([st], [m], s=45, color=BLUE, edgecolors="white", linewidths=1.5, zorder=3)
        ax.annotate(f"{m:.1f}", (st, m), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7,
                    color=INK)
    y = np.mean(cer[pl[pick]])
    ax.scatter([pick], [y], s=170, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=4,
               label=f"chosen on val CER (val {np.mean(val[pl[pick]]):.1f}, test {y:.1f})")
    ax.legend(frameon=False, fontsize=7, loc="upper center", labelcolor=INK)
    ax.set_xticks(range(8))
    ax.set_xticklabels([f"{s},{s + 8}" for s in range(8)])
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(0, max(np.mean(v) for v in (cer[s] for s in pl.values())) * 1.2)
    style(ax, "electrodes kept on each band (index i, i+8)", "test CER % (greedy)")
    ax.set_title("2 electrodes per band: which pair (dots = seeds)", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"channels_pairs.{ext}", dpi=200)
    print(f"wrote {out}/channels_pairs.{{pdf,png}}")


if __name__ == "__main__":
    main()
