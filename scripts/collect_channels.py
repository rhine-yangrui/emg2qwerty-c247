"""Collect finished RQ5 runs (logs/channels/) into results/channels.csv (same columns as results.csv).

Run ON THE VM from the repo root after runs finish (CPU is enough):
    python scripts/collect_channels.py [--member NAME]
Per run: best-val-checkpoint val/test greedy CER from <name>.out (trainer.validate/test on the best
checkpoint; test = whole session), params/MFLOPs from scripts/model_stats.py, wall time from the
Hydra dir creation to <name>.done, and in `notes` the test IER/DER/SER plus the keyboard-half split
from <name>/channel_analysis.json. Beam+LM rows (from <name>/lm_tuning/results_fixed.json, written
by `tune_lm.py --fixed 2 2`) are added as separate rows, like results.csv does. Each run's
channel_analysis.json (per-hand S/D/I counts, val and test) is copied to results/channel_analysis/<name>.json.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import subprocess
import sys

import yaml
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from model_stats import stats  # noqa: E402

COLUMNS = ["date", "member", "exp_name", "branch", "commit", "command_overrides", "max_epochs", "decoder",
           "best_val_CER", "test_CER", "train_time_h", "seed", "params_M", "MFLOPs_per_s", "notes"]
LOGS = REPO / "logs" / "channels"


def overrides_of(name: str) -> str:
    """The overrides the run was actually launched with (Hydra's record), minus its log dir."""
    ov = yaml.safe_load((LOGS / name / "hydra_configs" / "overrides.yaml").read_text())
    return " ".join(o for o in ov if not o.startswith("hydra.run.dir="))


def last_metric(text: str, key: str) -> float | None:
    m = re.findall(rf"'{re.escape(key)}': ([0-9.]+)", text)
    return float(m[-1]) if m else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--member", default="xiaomeng")
    p.add_argument("--out", type=Path, default=REPO / "results" / "channels.csv")
    args = p.parse_args()

    def commit_at(ts: float) -> str:
        """Last commit that changed the training code (emg2qwerty/, config/) before the run started. Code is
        rsynced to the VM around each commit (sometimes seconds before it), hence a 2-minute grace."""
        out = subprocess.run(["git", "log", "-1", "--format=%h", f"--until=@{int(ts) + 120}", "HEAD", "--",
                              "emg2qwerty", "config"], capture_output=True, text=True, cwd=REPO).stdout.strip()
        return out or "?"

    rows, stat_cache = [], {}
    for done in sorted(LOGS.glob("ch_*.done")):
        name = done.name[: -len(".done")]
        if done.read_text().strip() != "0":
            print(f"skip {name}: exit {done.read_text().strip()}")
            continue
        text = (LOGS / f"{name}.out").read_text(errors="replace")
        ov = overrides_of(name)
        ov_list = ov.split()
        model_ov = [o for o in ov_list if o.startswith(("module.", "+module.", "select_electrodes.", "to_tensor."))]
        key = " ".join(model_ov)
        if key not in stat_cache:
            stat_cache[key] = stats(name, "cnn_lstm_ctc", model_ov)
        st = stat_cache[key]
        run_dir = LOGS / name
        hydra_cfg = run_dir / "hydra_configs" / "config.yaml"
        hours = ((done.stat().st_mtime - hydra_cfg.stat().st_mtime) / 3600) if hydra_cfg.exists() else None
        seed = re.search(r"seed=(\d+)", ov).group(1)
        epochs = re.search(r"max_epochs=(\d+)", ov).group(1)

        notes = []
        t = {k: last_metric(text, f"test/{k}") for k in ("IER", "DER", "SER")}
        notes.append("test " + " ".join(f"{k} {v:.2f}" for k, v in t.items() if v is not None))
        ana = run_dir / "channel_analysis.json"
        if ana.exists():
            full = json.loads(ana.read_text())
            full["checkpoint"] = full["checkpoint"].split("/emg2qwerty/", 1)[-1]  # repo-relative
            copy = args.out.parent / "channel_analysis" / f"{name}.json"  # per-hand S/D/I counts, in git
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_text(json.dumps(full, indent=2))
            a = full["test"]
            bh = a["by_hand"]
            notes.append("test CER by key hand: " + " ".join(
                f"{h} {bh[h]['CER']:.2f} (n={bh[h]['n']})" for h in ("left", "right", "space") if h in bh))
        notes.append(f"L4 shared by parallel runs; VM logs/channels/{name}")
        date = dt.date.fromtimestamp(done.stat().st_mtime).isoformat()
        rec = LOGS / f"{name}.commit"  # written by the worker at launch (runs before 2026-12-03 lack it)
        if rec.exists():
            lines = rec.read_text().split("\n")
            commit = lines[0].strip() + ("+dirty" if any(l.strip() for l in lines[1:]) else "")
        else:
            commit = commit_at(hydra_cfg.stat().st_mtime) if hydra_cfg.exists() else "?"
        base = {"date": date, "member": args.member, "exp_name": name, "branch": "exp/channels", "commit": commit,
                "max_epochs": epochs, "seed": seed, "params_M": st["params_M"], "MFLOPs_per_s": st["MFLOPs_per_s"]}
        rows.append({**base, "command_overrides": ov, "decoder": "ctc_greedy",
                     "best_val_CER": f"{last_metric(text, 'val/CER'):.2f}",
                     "test_CER": f"{last_metric(text, 'test/CER'):.2f}",
                     "train_time_h": f"{hours:.2f}" if hours else "", "notes": "; ".join(notes)})

        lm = run_dir / "lm_tuning" / "results_fixed.json"
        if lm.exists():
            r = json.loads(lm.read_text())
            rows.append({**base, "command_overrides": f"eval: tune_lm.py --fixed 2 2 ckpt {Path(r['checkpoint']).name}",
                         "decoder": "ctc_beam+6gramLM", "best_val_CER": f"{r['best_val']['CER']:.2f}",
                         "test_CER": f"{r['test']['CER']:.2f}", "train_time_h": "",
                         "notes": f"whole-session val/test; test IER {r['test']['IER']:.2f} DER {r['test']['DER']:.2f} "
                                  f"SER {r['test']['SER']:.2f}"})

    args.out.parent.mkdir(exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['exp_name']:28s} {r['decoder']:18s} val {r['best_val_CER']:>6s} test {r['test_CER']:>6s} "
              f"{r['params_M']}M | {r['notes'][:110]}")
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
