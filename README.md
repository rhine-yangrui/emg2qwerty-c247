# C147/C247 Final Project (Fall 2026) — emg2qwerty

Keystroke prediction from wrist sEMG for subject **#89335547**. **Due 2026-12-07.**
Required: ≥1 recurrent model vs. the TDS baseline, plus ≥1 extra direction. Built on Meta's
[emg2qwerty](https://arxiv.org/abs/2410.20081) (forked from the course repo, pretrained checkpoints removed).

## Results so far (40 epochs, test CER %, full table in `results.csv`)

| Model | greedy | beam + 6-gram LM | params (M) | MFLOPs / s of EMG |
|---|---|---|---|---|
| **CNN+biLSTM, stride 4** | **17.70** | **7.91** | 6.92 | 710 |
| CNN+biLSTM, stride 2 | 20.73 | 10.22 | 6.92 | 1116 |
| CNN+Transformer, stride 4 | 21.55 | 10.37 | 6.40 | 792 |
| biLSTM | 22.33 | 11.71 | 4.56 | 1339 |
| TDS baseline | 24.18 | 10.76 | 5.29 | 1981 |
| GRU (bi) | 25.68 | 12.08 | 3.64 | 1110 |
| uni-LSTM (param-matched) | 27.06 | 15.17 | 4.62 | 1355 |
| Transformer (no downsampling)* | 70.63 | 45.34 | 4.04 | 1668 |
| vanilla RNN (bi) | 79.58 | 56.32 | 1.80 | 651 |

Bidirectional models see the whole session at test time (offline); TDS / uni-LSTM are streaming-compatible.
Params / FLOPs / test-time context for every model: `model_stats.csv` (regenerate with `scripts/model_stats.py`).
\* Not converged at 40 epochs (train loss 1.65 vs 0.74 with stride-4 conv; val CER 68 too, so not a test-time chunking issue). Same lr/schedule as the RNNs — needs tuning before concluding Transformers are worse.

## Setup

**Data** (not in git): subject 89335547 from the course Box link
<https://ucla.box.com/s/3xc4nwpfjfpo6ydjs94t0v2kuq37d5eg> → unzip so the 18 `.hdf5` files sit directly in `data/`.
Splits (16 train / 1 val / 1 test) are fixed in `config/user/single_user.yaml` — don't edit.

**GPU VM on GCP** (own project + $50 coupon, billing account "Billing Account for Education" — the Free Trial one can't use GPUs):
```bash
brew install --cask gcloud-cli && gcloud auth login && gcloud config set project <PROJECT_ID>
bash scripts/gcp/find_gpu_vm.sh          # finds a zone with a free T4 (else L4) and creates the VM
gcloud config set compute/zone <ZONE>  &&  gcloud compute ssh nndl-vm
# on the VM:
sudo apt-get install -y gh && gh auth login && gh auth setup-git
gh repo clone rhine-yangrui/emg2qwerty-c247 ~/emg2qwerty && cd ~/emg2qwerty
bash scripts/gcp/setup_vm.sh             # venv + deps + kenlm + sanity check
```
Upload data from your laptop with `gcloud compute scp 89335547.zip nndl-vm:~/` (slow from home, ~4 h) and unzip into `data/`.
**Stop the VM when idle**: `gcloud compute instances stop nndl-vm` (T4 ≈ $0.54/h, L4 ≈ $0.85/h).
If `start` fails with `ZONE_RESOURCE_POOL_EXHAUSTED`, snapshot the disk and recreate elsewhere:
`SNAPSHOT=<snap> VM_NAME=<new> bash scripts/gcp/find_gpu_vm.sh`.

## Run

```bash
python -m emg2qwerty.train user=single_user model=<tds_conv_ctc|rnn_ctc|lstm_ctc|gru_ctc|lstm_uni_ctc|cnn_lstm_ctc|transformer_ctc|cnn_transformer_ctc> trainer.max_epochs=40
# override any hyperparameter on the command line, e.g. module.conv_stride=4 module.bidirectional=false

# re-evaluate a checkpoint with beam search + LM (quote the path: '=' in the filename breaks Hydra)
python -m emg2qwerty.train user=single_user model=<same model> train=False decoder=ctc_beam \
  'checkpoint="/abs/path/logs/<date>/<time>/checkpoints/epoch=39-step=4800.ckpt"'
```
Outputs go to `logs/<date>/<time>/` (git-ignored). Run long jobs in `tmux`. ~1 min/epoch on a T4 for TDS.

```bash
# params, MFLOPs per second of EMG, test-time context (CPU is enough; LSTM FLOPs are analytic)
python scripts/model_stats.py [--csv model_stats.csv]            # all models
python scripts/model_stats.py cnn_lstm_ctc module.conv_stride=8   # one ad-hoc config

# tune lm_weight / insertion_bonus on the WHOLE val session, then decode test once
python scripts/tune_lm.py /abs/path/to/checkpoint.ckpt cnn_lstm_ctc module.conv_stride=4
python scripts/tune_lm.py /abs/path/to/checkpoint.ckpt cnn_lstm_ctc module.conv_stride=4 --fixed 2 2  # no grid
```
`tune_lm.py` caches emissions and writes `results.json` to `<run dir>/lm_tuning/`. The default
`decoder=ctc_beam` eval decodes val in independent 4 s windows (LM context cut at each window), so
its val CER is pessimistic and not suitable for tuning.

## Code

| File | Contents |
|---|---|
| `emg2qwerty/lightning.py` | data module; `TDSConvCTCModule` (baseline); `RNNCTCModule` (RNN/LSTM/GRU, optional strided-conv front end); `TransformerCTCModule` |
| `emg2qwerty/modules.py` | blocks: `SpectrogramNorm`, rotation-invariant MLP, `TDSConvEncoder`, `RNNEncoder`, `TransformerEncoder` (chunked on long inputs), `TemporalConvDownsample` |
| `emg2qwerty/transforms.py` | log-spectrogram + augmentations |
| `config/model/*.yaml` | one file per model |
| `scripts/model_stats.py` / `scripts/tune_lm.py` | params + FLOPs table / LM hyperparameter tuning (see Run) |
| `scripts/gcp/launch_phase1.sh` | the pre-branch runs (100-epoch main table, 3 seeds; RNN + grad clipping) |

Pipeline: 2 kHz EMG, 4 s windows → log-spectrogram (125 Hz frames) → model → per-frame char/blank log-probs → CTC loss → greedy or beam+LM decoding → CER.
**If your model downsamples in time**, override `emission_lengths()` in the LightningModule (see `RNNCTCModule`) so CTC gets correct output lengths.

## Team rules

- `main` must always run; develop on a branch, merge when it works.
- Fair comparisons: seed 1501, 40 epochs, same splits; change one thing at a time; select on val, report test.
  Fixed epoch budget, no early stopping (the cosine LR only anneals at the end; the best-val checkpoint is used anyway).
- Never commit data / checkpoints / logs. **Log every finished run as a row in `results.csv`** (with commit hash,
  `seed`, `params_M`, `MFLOPs_per_s` from `scripts/model_stats.py`).
- Main table (TDS, CNN+biLSTM s4, CNN+Transformer s4): 100 epochs, seeds 1501/1502/1503, mean ± std;
  beam+LM with `lm_weight` / `insertion_bonus` tuned on val (seed 1501 checkpoint) via `tune_lm.py`.

### Direction branches (sampling rate / channels / data efficiency)
- Branch from tag `anchor-v1`: `exp/sampling-rate`, `exp/channels`, `exp/data-efficiency`.
- Anchor recipe: `model=cnn_lstm_ctc module.conv_stride=4`, 40 epochs, seed 1501 for sweeps; add seeds 1502/1503 at key points.
- Prefer adding transforms / configs / scripts over editing shared code. Log to `results/<direction>.csv`
  (same columns as `results.csv`) so merges don't conflict.
- Sampling rate: anti-alias low-pass before decimating; adjust `n_fft` / `hop_length` to keep 125 Hz frames;
  `in_features = (n_fft // 2 + 1) * electrode_channels`.
- Channels: modules take `num_bands` / `electrode_channels` (defaults 2 / 16). Single-hand models + per-key error
  split by keyboard half; per band keep 16/8/4/2 **evenly spaced** electrodes (`RandomBandRotation` offsets must match).
- Data efficiency: 1/2/4/8/16 train sessions with `max_epochs` scaled by 16/n so the number of steps stays ~constant
  (the one place epochs are not fixed).

## Citation

```
@misc{sivakumar2024emg2qwerty,
  title={emg2qwerty: A Large Dataset with Baselines for Touch Typing using Surface Electromyography},
  author={Sivakumar, Viswanath and Seely, Jeffrey and Du, Alan and Bittner, Sean R and Berenzweig, Adam and Bolarinwa, Anuoluwapo and Gramfort, Alexandre and Mandel, Michael I},
  year={2024}, eprint={2410.20081}, archivePrefix={arXiv}, primaryClass={cs.LG}
}
```
