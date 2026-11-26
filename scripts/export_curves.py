"""Export training curves from TensorBoard logs into a CSV and report figures.

Usage (on the VM, from the repo root):
    python scripts/export_curves.py --out figures
Writes figures/curves.csv (long format: run, tag, x, value) and
    convergence.{pdf,png}  windowed val CER per epoch, 40- vs 100-epoch schedules (RQ1)
    rnn_trainability.{pdf,png}  vanilla RNN: pre-clipping gradient norm and val CER,
                                 clipping x stride-4 downsampling (RQ2)
Runs whose logs are missing are skipped with a warning.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
P1 = "logs/phase1"
RUNS = {  # name -> log dir (relative to the repo)
    "tds_40": "logs/2026-11-23/04-55-52",
    "tds_100": f"{P1}/tds_100ep_s1501",
    "lstm_40": "logs/2026-11-23/17-27-58",
    "lstm_100": f"{P1}/lstm_100ep_s1501",
    "cnn_lstm_s4_40": "logs/2026-11-23/21-47-58",
    "cnn_lstm_s4_100": f"{P1}/cnn_lstm_s4_100ep_s1501",
    "rnn": f"{P1}/rnn_40ep_s1501",
    "rnn_clip": f"{P1}/rnn_clip1_40ep_s1501",
    "cnn_rnn_s4": f"{P1}/cnn_rnn_s4_40ep_s1501",
    "cnn_rnn_s4_clip": f"{P1}/cnn_rnn_s4_clip1_40ep_s1501",
}
TAGS = ("val/CER", "train/loss", "grad_2.0_norm_total_step", "lr-Adam")

# Categorical slots 1-3 (validated: CVD-separated; low-contrast slots are direct-labelled).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e6e5e0"


def load(run_dir: Path) -> dict[str, np.ndarray]:
    """Scalars from the training event file (the one with the most val/CER points;
    the post-training val/test evaluations write their own single-point files)."""
    best: dict[str, np.ndarray] = {}
    for f in sorted(run_dir.glob("lightning_logs/version_*/events.out.tfevents.*")):
        acc = EventAccumulator(str(f), size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags()["scalars"]
        cur = {t: np.array([[e.step, e.value] for e in acc.Scalars(t)]) for t in TAGS if t in tags}
        if len(cur.get("val/CER", [])) > len(best.get("val/CER", [])):
            best = cur
    if "val/CER" in best:  # validation runs once per epoch: x = epoch (1-based)
        v = best["val/CER"]
        best["val/CER"] = np.column_stack([np.arange(1, len(v) + 1), v[:, 1]])
    return best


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


def end_labels(ax, items: list[tuple[np.ndarray, str]], min_gap: float) -> None:
    """Direct labels at the line ends, nudged apart vertically (data units) so they never overlap."""
    items = sorted(items, key=lambda it: it[0][-1, 1])
    ys = [xy[-1, 1] for xy, _ in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    for (xy, text), y in zip(items, ys):
        ax.annotate(text, xy=(xy[-1, 0], xy[-1, 1]), xytext=(xy[-1, 0] + 2, y), textcoords="data",
                    va="center", fontsize=8, color=INK)


def convergence(data: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    series = [("tds", "TDS", BLUE), ("lstm", "biLSTM", ORANGE), ("cnn_lstm_s4", "CNN+biLSTM s4", AQUA)]
    labels = []
    for key, label, color in series:
        for ep, ls in ((100, "-"), (40, "--")):
            d = data.get(f"{key}_{ep}", {}).get("val/CER")
            if d is None:
                continue
            ax.plot(d[:, 0], d[:, 1], ls, color=color, linewidth=2 if ep == 100 else 1.5,
                    label=f"{label}, {ep} ep")
            if ep == 100:
                labels.append((d, label))
    end_labels(ax, labels, min_gap=2.2)
    ax.set_ylim(10, 60)
    ax.set_xlim(0, 118)
    style(ax, "epoch", "val CER, 4 s windows (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=1)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"convergence.{ext}", dpi=200)
    plt.close(fig)


def rnn_trainability(data: dict, out: Path) -> None:
    fig, (ax_g, ax_v) = plt.subplots(1, 2, figsize=(7.5, 3.0))
    series = [("rnn", "RNN", BLUE, "-"), ("rnn_clip", "RNN + clip", BLUE, "--"),
              ("cnn_rnn_s4", "CNN+RNN s4", ORANGE, "-"), ("cnn_rnn_s4_clip", "CNN+RNN s4 + clip", ORANGE, "--")]
    labels = []
    for key, label, color, ls in series:
        d = data.get(key, {})
        if "grad_2.0_norm_total_step" in d:
            g = d["grad_2.0_norm_total_step"]
            ax_g.plot(g[:, 0], g[:, 1], ls, color=color, linewidth=1.2, label=label)  # logged every 50 steps
        if "val/CER" in d:
            v = d["val/CER"]
            ax_v.plot(v[:, 0], v[:, 1], ls, color=color, linewidth=1.5, label=label)
            labels.append((v, label))
    end_labels(ax_v, labels, min_gap=6)
    ax_g.set_yscale("log")
    style(ax_g, "training step", "gradient norm before clipping")
    style(ax_v, "epoch", "val CER, 4 s windows (%)")
    ax_v.set_xlim(0, 62)
    ax_v.set_ylim(0, 105)
    ax_g.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"rnn_trainability.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=REPO / "figures")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = {}
    for name, rel in RUNS.items():
        d = load(REPO / rel)
        if not d:
            print(f"warning: no logs for {name} ({rel})")
            continue
        data[name] = d
    with (args.out / "curves.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "log_dir", "tag", "x", "value"])
        for name, d in data.items():
            for tag, arr in d.items():
                w.writerows([name, RUNS[name], tag, int(x), round(float(y), 5)] for x, y in arr)
    convergence(data, args.out)
    rnn_trainability(data, args.out)
    print(f"wrote {args.out}/curves.csv, convergence.pdf/png, rnn_trainability.pdf/png")


if __name__ == "__main__":
    main()
