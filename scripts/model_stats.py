"""Parameter count, compute (MFLOPs per second of EMG) and test-time context per model.

Usage (from the repo root, CPU is enough):
    python scripts/model_stats.py                        # all models in the results table
    python scripts/model_stats.py cnn_lstm_ctc module.conv_stride=8   # one ad-hoc config
    python scripts/model_stats.py --csv model_stats.csv  # also write a CSV

FLOPs are counted with torch.utils.flop_counter.FlopCounterMode (1 multiply-add = 2 FLOPs)
for a 10 s input, divided by 10, so convolution edge effects and the Transformer's
chunking are amortised as at test time. Recurrent layers are cross-checked against the
analytic count 2*g*(in*h + h*h) per step, layer and direction (g = 4 LSTM, 3 GRU, 1 RNN);
if FlopCounterMode misses them the analytic count is used instead.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.flop_counter import FlopCounterMode

from emg2qwerty.modules import RNNEncoder, TDSConvEncoder, TransformerEncoder

REPO = Path(__file__).resolve().parents[1]
FRAME_HZ = 125  # log-spectrogram frame rate (2 kHz EMG, hop 16)
SECONDS = 10

# name -> (model config, overrides); names follow results.csv exp_name prefixes.
MODELS: dict[str, tuple[str, list[str]]] = {
    "tds": ("tds_conv_ctc", []),
    "cnn_tds_s4": ("cnn_tds_ctc", []),
    "rnn_bi": ("rnn_ctc", []),
    "lstm_bi": ("lstm_ctc", []),
    "gru_bi": ("gru_ctc", []),
    "lstm_uni_h256": ("lstm_uni_ctc", []),
    "lstm_uni_h448": ("lstm_uni_ctc", ["module.hidden_size=448"]),
    "cnn_lstm_s1": ("cnn_lstm_ctc", ["module.conv_stride=1"]),
    "cnn_lstm_s2": ("cnn_lstm_ctc", []),
    "cnn_lstm_s4": ("cnn_lstm_ctc", ["module.conv_stride=4"]),
    "cnn_lstm_s2_uni": ("cnn_lstm_ctc", ["module.bidirectional=false"]),
    "cnn_rnn_s4": ("cnn_lstm_ctc", ["module.cell_type=rnn", "module.conv_stride=4"]),
    "cnn_lstm_s4_uni": ("cnn_lstm_ctc", ["module.conv_stride=4", "module.bidirectional=false"]),
    "cnn_lstm_s4_uni_h448": ("cnn_lstm_ctc", ["module.conv_stride=4", "module.bidirectional=false", "module.hidden_size=448"]),
    "cnn_lstm_s4_k8": ("cnn_lstm_ctc", ["module.conv_stride=4", "module.conv_kernel=8"]),
    "cnn_lstm_s8_k8": ("cnn_lstm_ctc", ["module.conv_stride=8", "module.conv_kernel=8"]),
    "cnn_lstm_s16_k16": ("cnn_lstm_ctc", ["module.conv_stride=16", "module.conv_kernel=16"]),
    "tf": ("transformer_ctc", []),
    "cnn_tf_s2": (
        "cnn_transformer_ctc",
        ["module.conv_stride=2", "module.chunk_len=320", "module.chunk_context=60"],
    ),
    "cnn_tf_s4": ("cnn_transformer_ctc", []),
    "cnn_tf_s8_k8": (
        "cnn_transformer_ctc",
        ["module.conv_stride=8", "module.conv_kernel=8", "module.chunk_len=80", "module.chunk_context=15"],
    ),
}

GATES = {"LSTM": 4, "GRU": 3, "RNN_TANH": 1, "RNN_RELU": 1}  # keyed by nn.RNNBase.mode


def build(model: str, overrides: list[str]):
    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg = compose("base", overrides=[f"model={model}", *overrides])
    module = instantiate(
        cfg.module,
        optimizer=cfg.optimizer,
        lr_scheduler=cfg.lr_scheduler,
        decoder=cfg.decoder,  # greedy: no LM file needed
        _recursive_=False,
    )
    return module.eval(), cfg


def frame_rate(module) -> float:
    stride = module.hparams.get("conv_stride", 1) if module.hparams.get("conv_channels") else 1
    return FRAME_HZ / stride


def rnn_analytic_flops(enc: RNNEncoder, steps: int) -> int:
    rnn = enc.rnn
    g, h, dirs = GATES[rnn.mode], rnn.hidden_size, 2 if rnn.bidirectional else 1
    total, in_size = 0, rnn.input_size
    for _ in range(rnn.num_layers):
        total += dirs * steps * 2 * g * (in_size * h + h * h)
        in_size = h * dirs
    return total


def context(module, cfg) -> str:
    enc = next(m for m in module.model if isinstance(m, (TDSConvEncoder, RNNEncoder, TransformerEncoder)))
    hz = frame_rate(module)
    if isinstance(enc, TDSConvEncoder):
        rf = len(cfg.module.block_channels) * (cfg.module.kernel_width - 1) + 1
        return f"conv receptive field {rf / hz:.2f} s"
    if isinstance(enc, RNNEncoder):
        return "whole session (bidirectional)" if enc.rnn.bidirectional else "all past frames (causal)"
    return (
        f"chunk of {enc.chunk_len / hz:.2f} s "
        f"(centre {(enc.chunk_len - 2 * enc.chunk_context) / hz:.2f} s kept)"
    )


def stats(name: str, model: str, overrides: list[str]) -> dict:
    module, cfg = build(model, overrides)
    net = module.model
    params = sum(p.numel() for p in net.parameters())

    T = SECONDS * FRAME_HZ
    x = torch.randn(T, 1, module.num_bands, module.electrode_channels, cfg.module.in_features // module.electrode_channels)
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        net(x)
    flops = counter.get_total_flops()

    note = ""
    for enc in net.modules():
        if isinstance(enc, RNNEncoder):
            # FlopCounterMode sees vanilla RNNs (decomposed into matmuls on CPU) but not
            # fused LSTM/GRU kernels. Count the recurrent layers alone and swap that
            # count for the analytic one.
            steps = round(SECONDS * frame_rate(module))
            analytic = rnn_analytic_flops(enc, steps)
            rnn_counter = FlopCounterMode(display=False)
            with torch.no_grad(), rnn_counter:
                enc.rnn(torch.randn(steps, 1, enc.rnn.input_size))
            counted = rnn_counter.get_total_flops()
            flops += analytic - counted
            note = f"recurrent FLOPs analytic (FlopCounter saw {counted / analytic:.0%})"

    return {
        "name": name,
        "model": model,
        "overrides": " ".join(overrides),
        "params_M": round(params / 1e6, 3),
        "MFLOPs_per_s": round(flops / SECONDS / 1e6, 1),
        "frame_rate_hz": frame_rate(module),
        "test_context": context(module, cfg),
        "note": note,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", help="model config name (default: all in MODELS)")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides for an ad-hoc model")
    parser.add_argument("--csv", type=Path, help="also write results to this CSV")
    args = parser.parse_args()

    todo = {args.model: (args.model, args.overrides)} if args.model else MODELS
    rows = [stats(name, m, ov) for name, (m, ov) in todo.items()]

    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
