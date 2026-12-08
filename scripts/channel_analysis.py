"""RQ5 analysis: greedy CER on whole val/test sessions, with errors split by keyboard half.

Each target key is assigned to the hand that types it in standard touch typing (left: 1-5 / q-t /
a-g / z-b and their shifted symbols; right: 6-0 / y-p / h-; / n-/ and the keys right of them,
plus Backspace and Enter); Space is reported separately (thumbs). Errors are attributed through
the same Levenshtein alignment as `CharacterErrorRates`:
  - deletion (target key missed) and substitution -> the hand of the *target* key,
  - insertion (extra predicted key)               -> the hand of the *predicted* key.
Per-hand rates are divided by the number of target keys of that hand, so left + right + space
error counts add up to the overall CER numerator.

Usage (repo root):
    python scripts/channel_analysis.py CKPT cnn_lstm_ctc module.conv_stride=4 [data overrides...]
The data overrides must match training (e.g. `to_tensor.fields=[emg_left]`, or
`select_electrodes.num_channels=4`); the architecture comes from the checkpoint.
Reuses <run dir>/lm_tuning/emissions.npz if tune_lm.py already cached the emissions
(same whole-session protocol), else computes and caches them there.
Writes <run dir>/channel_analysis.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import Levenshtein
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import get_class
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_lm import compute_emissions  # noqa: E402

from emg2qwerty.data import LabelData  # noqa: E402
from emg2qwerty.decoder import CTCGreedyDecoder  # noqa: E402
from emg2qwerty.metrics import CharacterErrorRates  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

LEFT = set("`12345qwertasdfgzxcvb" "~!@#$%QWERTASDFGZXCVB")
RIGHT = set("67890-=yuiop[]\\hjkl;'nm,./" "^&*()_+YUIOP{}|HJKL:\"NM<>?" "⌫⏎")  # + Backspace, Enter
SPACE = set(" ")


def hand(c: str) -> str:
    if c in LEFT:
        return "left"
    if c in RIGHT:
        return "right"
    if c in SPACE:
        return "space"
    return "other"


def split_errors(pred: str, target: str) -> dict[str, Counter]:
    """Per-hand counts: n (target keys), S, D (by target key), I (by predicted key)."""
    out = {h: Counter() for h in ("left", "right", "space", "other")}
    for c in target:
        out[hand(c)]["n"] += 1
    # editops(pred, target) turns pred into target: 'insert' = missed target key (deletion
    # error), 'delete' = extra predicted key (insertion error); see CharacterErrorRates.
    for op, i, j in Levenshtein.editops(pred, target):
        if op == "insert":
            out[hand(target[j])]["D"] += 1
        elif op == "replace":
            out[hand(target[j])]["S"] += 1
        else:
            out[hand(pred[i])]["I"] += 1
    return out


def summarize(counts: dict[str, Counter]) -> dict[str, dict]:
    res = {}
    for h, c in counts.items():
        if c["n"] == 0 and not any(c[k] for k in "SDI"):
            continue
        n = max(c["n"], 1)
        res[h] = {"n": c["n"], **{k: c[k] for k in "SDI"},
                  "CER": round(100 * (c["S"] + c["D"] + c["I"]) / n, 2),
                  "SER": round(100 * c["S"] / n, 2), "DER": round(100 * c["D"] / n, 2),
                  "IER": round(100 * c["I"] / n, 2)}
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("model")
    p.add_argument("overrides", nargs="*")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    ckpt = args.checkpoint.resolve()
    run_dir = ckpt.parent.parent
    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg = compose("base", overrides=[f"model={args.model}", *args.overrides])

    cache = run_dir / "lm_tuning" / "emissions.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        sessions = {"val": list(z["val"]), "test": list(z["test"])}
        print(f"loaded cached emissions {cache}")
    else:
        module = get_class(cfg.module._target_).load_from_checkpoint(
            str(ckpt), optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler,
            decoder=OmegaConf.load(REPO / "config/decoder/ctc_greedy.yaml").decoder,
            map_location=args.device,
        ).eval().to(args.device)
        sessions = {s: compute_emissions(module, cfg, s, args.device) for s in ("val", "test")}
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, val=np.array(sessions["val"], dtype=object), test=np.array(sessions["test"], dtype=object))
        print(f"cached emissions -> {cache}")

    results = {"checkpoint": str(ckpt), "model": args.model, "overrides": args.overrides}
    for split, sess in sessions.items():
        metric = CharacterErrorRates()
        counts = {h: Counter() for h in ("left", "right", "space", "other")}
        for s in sess:
            em = s["emissions"]
            pred = CTCGreedyDecoder().decode_batch(em[:, None, :], np.array([len(em)]))[0]
            target = LabelData.from_labels(s["targets"])
            metric.update(prediction=pred, target=target)
            for h, c in split_errors(pred.text, target.text).items():
                counts[h].update(c)
        overall = {k: round(v, 3) for k, v in metric.compute().items()}
        results[split] = {"overall": overall, "by_hand": summarize(counts)}
        print(split, overall)
        for h, r in results[split]["by_hand"].items():
            print(f"   {h:6s} {r}")

    out = run_dir / "channel_analysis.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
