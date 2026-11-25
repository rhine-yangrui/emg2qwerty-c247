"""Test-time context ablation: decode whole val/test sessions with the encoder applied in
overlapping chunks (as the Transformer is at test time) and report greedy CER per chunk size.
No training; CPU is enough.

Usage (from the repo root):
    python scripts/chunked_eval.py CKPT cnn_lstm_ctc module.conv_stride=4 --chunks 160:30 80:15 40:8
`--chunks LEN:CONTEXT` are in encoder frames (31.25 Hz at stride 4; 160:30 = the Transformer's
5.1 s chunk with 1 s context each side). The default test-time result is always included.
Writes <run dir>/chunked_eval.json (or --out).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import get_class
from omegaconf import OmegaConf

from emg2qwerty.data import LabelData
from emg2qwerty.decoder import CTCGreedyDecoder
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import RNNEncoder, TDSConvEncoder, TransformerEncoder, chunked_forward

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_lm import REPO, compute_emissions  # noqa: E402


def greedy_cer(sessions: list[dict]) -> dict:
    metric, decoder = CharacterErrorRates(), CTCGreedyDecoder()
    for s in sessions:
        em = s["emissions"]
        pred = decoder.decode_batch(em[:, None, :], np.array([len(em)]))[0]
        metric.update(prediction=pred, target=LabelData.from_labels(s["targets"]))
    return {k: round(v, 3) for k, v in metric.compute().items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("model")
    p.add_argument("overrides", nargs="*")
    p.add_argument("--chunks", nargs="+", default=["160:30", "80:15", "40:8"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="chunked_eval.json", help="file name inside the run dir")
    args = p.parse_args()

    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg = compose("base", overrides=[f"model={args.model}", *args.overrides])
    module = get_class(cfg.module._target_).load_from_checkpoint(
        str(args.checkpoint.resolve()), optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler,
        decoder=OmegaConf.load(REPO / "config/decoder/ctc_greedy.yaml").decoder,
        map_location=args.device,
    ).eval().to(args.device)
    enc = next(m for m in module.model if isinstance(m, (RNNEncoder, TDSConvEncoder, TransformerEncoder)))
    if isinstance(enc, TDSConvEncoder):
        sys.exit("TDS output length depends on the input length; chunking it is not supported")
    # "default" = how the model is tested normally: whole session for RNNs, the configured
    # chunking for Transformers (full attention over a whole session does not fit in memory).
    default_forward = enc.forward
    base_forward = enc._encode if isinstance(enc, TransformerEncoder) else enc.forward

    results = []
    for spec in ["default", *args.chunks]:
        if spec == "default":
            enc.forward = default_forward  # instance attribute shadows the class method
        else:
            length, ctx = map(int, spec.split(":"))
            enc.forward = lambda x, L=length, C=ctx: chunked_forward(base_forward, x, L, C)
        row = {"chunk": spec,
               "val": greedy_cer(compute_emissions(module, cfg, "val", args.device)),
               "test": greedy_cer(compute_emissions(module, cfg, "test", args.device))}
        print(json.dumps(row), flush=True)
        results.append(row)

    out = args.checkpoint.resolve().parent.parent / args.out
    out.write_text(json.dumps({"checkpoint": str(args.checkpoint), "model": args.model,
                               "overrides": args.overrides, "results": results}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
