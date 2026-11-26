"""Tune beam-search LM hyperparameters on the validation session, then decode test once.

Val and test are both decoded as WHOLE sessions (like the test protocol in
WindowedEMGDataModule), so the LM context is never cut at 4 s window boundaries.
Emissions are computed once and cached; the (lm_weight, insertion_bonus) grid is
then decoded on CPU in parallel.

Usage (from the repo root, on the VM):
    python scripts/tune_lm.py CKPT cnn_lstm_ctc module.conv_stride=4
    python scripts/tune_lm.py CKPT cnn_lstm_ctc module.conv_stride=4 --fixed 2 2   # no grid: decode val+test at (2, 2)
    python scripts/tune_lm.py CKPT cnn_lstm_ctc ... --chunk 160:30   # encoder in overlapping chunks (see chunked_eval.py)
Model config + overrides are only used to find the LightningModule class and the
val transforms; weights and architecture hparams come from the checkpoint.
Results go to <run dir>/lm_tuning/ (emissions.npz, results.json); with --chunk L:C to <run dir>/lm_tuning_chunk_L_C/. Re-running with other
--lm-weights / --insertion-bonuses adds those points to results.json and re-picks the best.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import get_class, instantiate
from omegaconf import OmegaConf

from emg2qwerty import transforms
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.decoder import CTCBeamDecoder
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import RNNEncoder, TDSConvEncoder, TransformerEncoder, chunked_forward

REPO = Path(__file__).resolve().parents[1]


def session_paths(cfg, split: str) -> list[Path]:
    return [REPO / "data" / f"{s['session']}.hdf5" for s in cfg.dataset[split]]


@torch.no_grad()
def compute_emissions(module, cfg, split: str, device: str) -> list[dict]:
    transform = transforms.Compose([instantiate(t) for t in cfg.transforms.val])
    out = []
    for path in session_paths(cfg, split):
        ds = WindowedEMGDataset(path, transform=transform, window_length=None, padding=(0, 0))
        batch = WindowedEMGDataset.collate([ds[0]])
        inputs = batch["inputs"].to(device)
        emissions = module(inputs)
        lengths = module.emission_lengths(
            batch["input_lengths"].to(device), T_in=inputs.shape[0], T_out=emissions.shape[0]
        )
        n = int(lengths[0])
        out.append({
            "emissions": emissions[:n, 0].float().cpu().numpy(),
            "targets": batch["targets"][: int(batch["target_lengths"][0]), 0].numpy(),
        })
    return out


def set_chunking(module, spec: str | None) -> None:
    """Apply the module's sequence encoder in overlapping chunks: `spec` = "LEN:CONTEXT" in encoder
    frames, or None for the default test-time behaviour (whole session; Transformers use their own
    configured chunking, since full attention over a whole session does not fit in memory)."""
    enc = next(m for m in module.model if isinstance(m, (RNNEncoder, TDSConvEncoder, TransformerEncoder)))
    if isinstance(enc, TDSConvEncoder):
        raise ValueError("TDS output length depends on the input length; chunking it is not supported")
    enc.__dict__.pop("forward", None)  # drop an earlier override; the class method is the default
    if spec is not None:
        length, ctx = map(int, spec.split(":"))
        base = enc._encode if isinstance(enc, TransformerEncoder) else enc.forward
        enc.forward = lambda x: chunked_forward(base, x, length, ctx)


def decode_cer(job: tuple[dict, float, float, list[dict]]) -> dict:
    dec_cfg, lm_weight, insertion_bonus, sessions = job
    decoder = CTCBeamDecoder(**dec_cfg, lm_weight=lm_weight, insertion_bonus=insertion_bonus)
    metric = CharacterErrorRates()
    for s in sessions:
        em = s["emissions"]
        pred = decoder.decode_batch(em[:, None, :], np.array([len(em)]))[0]
        metric.update(prediction=pred, target=LabelData.from_labels(s["targets"]))
    return {"lm_weight": lm_weight, "insertion_bonus": insertion_bonus,
            **{k: round(v, 3) for k, v in metric.compute().items()}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("model")
    p.add_argument("overrides", nargs="*")
    p.add_argument("--lm-weights", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    p.add_argument("--insertion-bonuses", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    p.add_argument("--fixed", type=float, nargs=2, metavar=("LM_WEIGHT", "BONUS"),
                   help="skip the grid; decode val and test at these values")
    p.add_argument("--chunk", metavar="LEN:CONTEXT", help="encoder in overlapping chunks (encoder frames)")
    p.add_argument("--workers", type=int, default=min(9, os.cpu_count() or 1))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    ckpt = args.checkpoint.resolve()
    out_dir = ckpt.parent.parent / ("lm_tuning" if args.chunk is None else f"lm_tuning_chunk_{args.chunk.replace(':', '_')}")
    out_dir.mkdir(exist_ok=True)

    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg = compose("base", overrides=[f"model={args.model}", *args.overrides])
    beam_cfg = OmegaConf.load(REPO / "config/decoder/ctc_beam.yaml").decoder
    dec_cfg = {
        "beam_size": beam_cfg.beam_size,
        "max_labels_per_timestep": beam_cfg.max_labels_per_timestep,
        "lm_path": str(REPO / "models/lm/wikitext-103-6gram-charlm.bin"),
        "delete_key": beam_cfg.delete_key,
    }

    cache = out_dir / "emissions.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        val, test = list(z["val"]), list(z["test"])
        print(f"loaded cached emissions {cache}")
    else:
        module = get_class(cfg.module._target_).load_from_checkpoint(
            str(ckpt), optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler,
            decoder=OmegaConf.load(REPO / "config/decoder/ctc_greedy.yaml").decoder,
            map_location=args.device,
        ).eval().to(args.device)
        set_chunking(module, args.chunk)
        val = compute_emissions(module, cfg, "val", args.device)
        test = compute_emissions(module, cfg, "test", args.device)
        np.savez(cache, val=np.array(val, dtype=object), test=np.array(test, dtype=object))
        print(f"cached emissions -> {cache}")

    # Re-running with new grid points extends results.json: earlier points are kept, not re-decoded.
    prev = []
    if not args.fixed and (out_dir / "results.json").exists():
        prev = json.loads((out_dir / "results.json").read_text())["val_grid"]
    done = {(r["lm_weight"], r["insertion_bonus"]) for r in prev}
    if args.fixed:
        grid = [tuple(args.fixed)]
    else:
        grid = [g for g in itertools.product(args.lm_weights, args.insertion_bonuses) if g not in done]
    new = []
    if grid:
        with Pool(min(args.workers, len(grid))) as pool:
            new = pool.map(decode_cer, [(dec_cfg, w, b, val) for w, b in grid])
    val_results = sorted(prev + new, key=lambda r: (r["lm_weight"], r["insertion_bonus"]))
    for r in val_results:
        print("val ", r)
    best = min(val_results, key=lambda r: r["CER"])
    test_result = decode_cer((dec_cfg, best["lm_weight"], best["insertion_bonus"], test))
    print("best on val:", best)
    print("test at best:", test_result)

    results = {"checkpoint": str(ckpt), "model": args.model, "overrides": args.overrides, "chunk": args.chunk,
               "decoder": dec_cfg, "val_grid": val_results, "best_val": best, "test": test_result}
    name = "results_fixed.json" if args.fixed else "results.json"
    (out_dir / name).write_text(json.dumps(results, indent=2))
    print(f"wrote {out_dir / name}")


if __name__ == "__main__":
    main()
