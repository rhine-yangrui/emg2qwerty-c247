"""RQ6 (data efficiency) figure: learning curve + validation curves.

    python scripts/rq6/plot_rq6.py export   # on the VM (needs tensorboard): logs/rq6 -> figures/rq6_curves.csv
    python scripts/rq6/plot_rq6.py          # anywhere: results/data-efficiency.csv + figures/rq6_curves.csv
                                            #   -> figures/rq6_data_efficiency.{pdf,png}
(a) test CER vs. minutes of training data (log scale), greedy and beam+LM; the nested curve is joined, the
    second, disjoint draws at 1 and 2 sessions are open markers.
(b) windowed val CER vs. optimizer step for the nested curve (every run gets the same ~4800 steps).
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CURVES = REPO / "figures/rq6_curves.csv"
ANCHOR = "logs/phase1/cnn_lstm_s4_clip1_40ep_s1501"
CURVE = ["n1", "n2", "n4", "n8", "n16"]  # n16 = the anchor
DRAWS = ["n1b", "n2b"]


def export() -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    dirs = {p.name.removesuffix("_s1501"): p for p in sorted((REPO / "logs/rq6").glob("*_s1501")) if p.is_dir()}
    dirs["n16"] = REPO / ANCHOR
    rows = []
    for run, d in dirs.items():
        best: list = []  # the training event file = the one with the most val points
        for f in sorted(d.glob("lightning_logs/version_*/events.out.tfevents.*")):
            acc = EventAccumulator(str(f), size_guidance={"scalars": 0})
            acc.Reload()
            if "val/CER" in acc.Tags()["scalars"] and len(acc.Scalars("val/CER")) > len(best):
                best = acc.Scalars("val/CER")
        rows += [(run, e.step + 1, round(e.value, 3)) for e in best]
    with open(CURVES, "w", newline="") as f:
        csv.writer(f).writerows([("run", "step", "val_CER"), *rows])
    print(f"{len(rows)} rows -> {CURVES}")


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE = "#2a78d6", "#eb6834"
    INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e6e5e0"
    RAMP = ["#a9c9f0", "#6fa3e3", "#2a78d6", "#1d5aa6", "#123b70"]  # blue, light -> dark = less -> more data

    minutes: dict[str, float] = {}
    cer: dict[tuple[str, str], float] = {}
    for r in csv.DictReader(open(REPO / "results/data-efficiency.csv")):
        name = r["exp_name"].split("_")[1]  # rq6_<name>_...
        cer[name, r["decoder"].split("+")[0]] = float(r["test_CER"])  # ctc_greedy / ctc_beam
        minutes[name] = float(re.search(r"([0-9.]+) min", r["notes"]).group(1))
    curves: dict[str, list[tuple[int, float]]] = {}
    for r in csv.DictReader(open(CURVES)):
        curves.setdefault(r["run"], []).append((int(r["step"]), float(r["val_CER"])))

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax in (a, b):
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)

    for dec, label, color in (("ctc_greedy", "greedy", BLUE), ("ctc_beam", "beam + LM", ORANGE)):
        xs = [minutes[n] for n in CURVE]
        ys = [cer[n, dec] for n in CURVE]
        a.plot(xs, ys, "-o", color=color, linewidth=2, markersize=6, label=f"{label}, nested subsets")
        a.plot([minutes[n] for n in DRAWS], [cer[n, dec] for n in DRAWS], "o", mfc="white", mec=color,
               mew=2, markersize=6, label=f"{label}, second draw")
        a.annotate(label, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                   fontsize=8, color=INK)
    for n in CURVE:
        a.annotate(f"{n[1:]}", (minutes[n], cer[n, "ctc_greedy"]), xytext=(0, 7), textcoords="offset points",
                   ha="center", fontsize=7, color=MUTED)
    a.set_xscale("log", base=2)
    a.set_xticks([15, 30, 60, 120, 240])
    a.set_xticklabels(["15", "30", "60", "120", "240"])
    a.set_xlim(11, 330)
    a.set_ylim(0, 50)
    a.set_xlabel("training data (minutes; labels = sessions)", color=MUTED)
    a.set_ylabel("test CER (%)", color=MUTED)
    a.set_title("(a) learning curve", fontsize=10, color=INK, loc="left")
    a.legend(frameon=False, fontsize=7, loc="upper right")

    for n, color in zip(CURVE, RAMP):
        pts = sorted(curves.get(n, []))
        if pts:
            b.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=1.5,
                   label=f"{n[1:]} session{'s' * (n != 'n1')}")
            b.annotate(n[1:], (pts[-1][0], pts[-1][1]), xytext=(4, 0), textcoords="offset points", va="center",
                       fontsize=7, color=INK)
    b.set_ylim(0, 100)
    b.set_xlabel("optimizer step", color=MUTED)
    b.set_ylabel("val CER (%, 4 s windows)", color=MUTED)
    b.set_title("(b) validation during training (greedy)", fontsize=10, color=INK, loc="left")
    b.legend(frameon=False, fontsize=7, loc="upper right")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(REPO / f"figures/rq6_data_efficiency.{ext}", dpi=200)
    print("figures/rq6_data_efficiency.{pdf,png}")


if __name__ == "__main__":
    export() if sys.argv[1:] == ["export"] else plot()
