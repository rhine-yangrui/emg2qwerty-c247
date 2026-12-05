"""RQ4 analysis: which errors grow at low sampling rates, and how much EMG power each rate keeps.

Run on the VM from the repo root, after `run_rq4.sh lm` (it reuses the emissions cached in lm_tuning/):
    python scripts/rq4/analyze_rq4.py            # writes results/sampling-rate-analysis.json

Errors: greedy test decoding. Substitutions are grouped by the finger that types the two keys in standard
touch typing (same finger, same hand, other hand, or one of them is Space).
Spectrum: Welch power spectrum of the raw 2 kHz EMG, averaged over all electrodes and the 18 sessions.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import Levenshtein
import numpy as np
from scipy.signal import welch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from emg2qwerty.data import EMGSessionData, LabelData  # noqa: E402
from emg2qwerty.decoder import CTCGreedyDecoder  # noqa: E402
from emg2qwerty.transforms import ToTensor  # noqa: E402

RUNS = {2000: "fs2000_s{}_nofm", 1000: "fs1000_s{}_nofm", 500: "fs500_s{}", 250: "fs250_s{}"}
SEEDS = (1501, 1502, 1503)
FINGERS = {  # US layout, unshifted and shifted symbols
    "L5": "`1qaz~!QAZ", "L4": "2wsx@WSX", "L3": "3edc#EDC", "L2": "45rtfgvb$%RTFGVB",
    "R2": "67yuhjnm^&YUHJNM", "R3": "8ik,*IK<", "R4": "9ol.(OL>", "R5": "0-=p[]\;'/)_+P{}|:\"?⌫⏎", "thumb": " ",
}
FINGER_OF = {c: f for f, keys in FINGERS.items() for c in keys}


def confusion(a: str, b: str) -> str:
    fa, fb = FINGER_OF.get(a, "other"), FINGER_OF.get(b, "other")
    if "thumb" in (fa, fb) or "other" in (fa, fb):
        return "space/other"
    if fa == fb:
        return "same finger"
    return "same hand" if fa[0] == fb[0] else "other hand"


def test_errors(run: str) -> dict[str, float]:
    """Errors per 100 target characters on the test session."""
    z = np.load(REPO / "logs/rq4" / run / "lm_tuning/emissions.npz", allow_pickle=True)
    counts, n = Counter(), 0
    for s in z["test"]:
        em = s["emissions"]
        pred = CTCGreedyDecoder().decode_batch(em[:, None, :], np.array([len(em)]))[0].text
        target = LabelData.from_labels(s["targets"]).text
        n += len(target)
        # editops turn the prediction into the target: 'insert' = missed key, 'delete' = extra key
        for op, i, j in Levenshtein.editops(pred, target):
            if op == "insert":
                counts["deletion"] += 1
            elif op == "delete":
                counts["insertion"] += 1
            else:
                counts["substitution"] += 1
                counts["sub: " + confusion(pred[i], target[j])] += 1
    return {k: 100 * v / n for k, v in counts.items()}


def spectrum() -> tuple[np.ndarray, np.ndarray]:
    psds = []
    for path in sorted((REPO / "data").glob("*.hdf5")):
        with EMGSessionData(path) as s:
            x = ToTensor()(s[0 : len(s)]).float().numpy()  # (T, band, electrode)
        f, p = welch(x, fs=2000, nperseg=512, axis=0)  # 3.9 Hz resolution
        psds.append(p.mean(axis=(1, 2)))
    return f, np.mean(psds, axis=0)


def main() -> None:
    errors = {}
    for fs, pattern in RUNS.items():
        per_seed = [test_errors(pattern.format(seed)) for seed in SEEDS]
        keys = sorted({k for e in per_seed for k in e})
        errors[fs] = {k: [round(e.get(k, 0.0), 3) for e in per_seed] for k in keys}
        print(fs, "Hz", {k: round(float(np.mean(v)), 2) for k, v in errors[fs].items()})
    f, p = spectrum()
    cumulative = np.cumsum(p) / p.sum()
    below = {fs: round(float(np.interp(fs / 2, f, cumulative)), 3) for fs in RUNS}
    print("share of EMG power below the Nyquist frequency:", below)
    out = REPO / "results/sampling-rate-analysis.json"
    out.write_text(json.dumps({
        "errors_per_100_chars": errors,
        "power_share_below_nyquist": below,
        "frequency_hz": [round(float(v), 1) for v in f],
        "cumulative_power": [round(float(v), 4) for v in cumulative],
    }, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
