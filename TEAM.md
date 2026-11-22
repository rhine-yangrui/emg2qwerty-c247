# Team Guide — C147/C247 Final Project (Fall 2026)

**Due: Mon 2026-12-07, 11:59 PM PST.** Task: keystroke prediction from sEMG on subject **#89335547**.
Required: compare ≥1 recurrent model (RNN/LSTM/GRU) against the TDS baseline, plus ≥1 extra direction (augmentation / channel ablation / data efficiency / sampling rate / own idea).

This repo is a snapshot of [Calvin-Pang/emg2qwerty@376923b](https://github.com/Calvin-Pang/emg2qwerty) (remote `upstream`), **without** Meta's 17 pretrained checkpoints (~1 GB, trained on other users; we train from scratch).

---

## 1. Setup

```bash
git clone <this repo> && cd emg2qwerty
pip install -r requirements.txt      # or: conda env create -f environment.yml
pip install -e .
```

**Data** (not in git): download subject #89335547 from the course Box link
<https://ucla.box.com/s/3xc4nwpfjfpo6ydjs94t0v2kuq37d5eg>, then put / symlink the `.hdf5` files under `data/`:

```bash
ln -s /path/to/89335547_data ./data     # data/<session>.hdf5
```

Splits are fixed in `config/user/single_user.yaml` (16 train / 1 val / 1 test session). **Do not edit them.** Val = model selection, test = final numbers only.

## 2. Run

```bash
# Train baseline (TDS). Use 40 epochs for all comparisons unless we agree otherwise.
python -m emg2qwerty.train user=single_user trainer.max_epochs=40

# Test a checkpoint (whole test session fed at once, no windowing)
python -m emg2qwerty.train user=single_user train=False \
  checkpoint=logs/<date>/<time>/checkpoints/<best>.ckpt decoder=ctc_greedy
```

Outputs go to `logs/<date>/<time>/` (git-ignored). Note `config/base.yaml` defaults to `max_epochs: 150`; the handout's ~1 h / 30% val CER reference is 40 epochs.

## 3. Code map

| File | What's there |
|---|---|
| `emg2qwerty/lightning.py` | `WindowedEMGDataModule`, `TDSConvCTCModule` (model + CTC loss + decoding + CER) |
| `emg2qwerty/modules.py` | building blocks (`SpectrogramNorm`, `MultiBandRotationInvariantMLP`, `TDSConvEncoder`) |
| `emg2qwerty/transforms.py` | preprocessing / augmentation (log-spectrogram, band rotation, jitter, SpecAugment) |
| `config/model/*.yaml` | model hyperparams + window length / padding |
| `config/transforms/*.yaml` | preprocessing pipeline |

Pipeline: raw EMG 2 kHz, 4 s windows (+900 ms past / 100 ms future padding) → log-spectrogram (`n_fft=64, hop=16` → **125 Hz frames**) → model → per-frame log-probs over chars + blank → CTC loss. Eval: greedy (or beam + 6-gram char LM in `models/lm/`) decoding → CER.

### ⚠️ Pitfall: temporal downsampling
`_step()` in `lightning.py` computes CTC `input_lengths` as `input_lengths - (T_in - T_out)`, which **assumes the encoder does not downsample in time**. If your model uses stride / pooling / patching, you must compute output lengths properly (e.g. `input_lengths // stride`), otherwise CTC silently uses wrong lengths. Also keep `T_out ≥ #chars + #repeated chars` per window.

## 4. How to add a model

1. Put new blocks in `modules.py`, new `LightningModule` in `lightning.py` (copy `TDSConvCTCModule`, swap the encoder; reuse loss/decoder/metrics code).
2. Add `config/model/<name>.yaml` (copy `tds_conv_ctc.yaml`, change `_target_` and hyperparams).
3. Run with `model=<name>`. Never edit the baseline configs in place — every experiment = a config file or command-line overrides.

## 5. Workflow rules

- `main` must always run. Work on a branch (`lstm`, `transformer`, `channel-ablation`, …) → PR → merge.
- **Fair comparison**: same seed (`seed: 1501`), same `max_epochs`, same decoder, same splits. Change one variable at a time.
- Don't commit data, checkpoints, logs (`.gitignore` covers them).
- **Log every finished run in `results.csv`** (one row per run, commit hash included) so every number in the report is reproducible.

## 6. Owners (fill in)

| Member | Direction | Branch |
|---|---|---|
|  | baseline repro + RNN/LSTM/GRU |  |
|  | CNN+RNN / Transformer |  |
|  | extra direction (TBD) |  |
