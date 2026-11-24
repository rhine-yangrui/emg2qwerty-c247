# C147/C247 Final Project (Fall 2026) — emg2qwerty

Keystroke prediction from wrist sEMG for subject **#89335547**. **Due 2026-12-07.**
Required: ≥1 recurrent model vs. the TDS baseline, plus ≥1 extra direction. Built on Meta's
[emg2qwerty](https://arxiv.org/abs/2410.20081) (forked from the course repo, pretrained checkpoints removed).

## Results so far (40 epochs, test CER %, full table in `results.csv`)

| Model | greedy | beam + 6-gram LM |
|---|---|---|
| **CNN+biLSTM, stride 4** | **17.70** | **7.91** |
| CNN+biLSTM, stride 2 | 20.73 | 10.22 |
| CNN+Transformer, stride 4 | 21.55 | 10.37 |
| biLSTM | 22.33 | 11.71 |
| TDS baseline | 24.18 | 10.76 |
| GRU (bi) | 25.68 | 12.08 |
| uni-LSTM (param-matched) | 27.06 | 15.17 |
| Transformer (no downsampling)* | 70.63 | 45.34 |
| vanilla RNN (bi) | 79.58 | 56.32 |

Bidirectional models see the whole session at test time (offline); TDS / uni-LSTM are streaming-compatible.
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

## Code

| File | Contents |
|---|---|
| `emg2qwerty/lightning.py` | data module; `TDSConvCTCModule` (baseline); `RNNCTCModule` (RNN/LSTM/GRU, optional strided-conv front end); `TransformerCTCModule` |
| `emg2qwerty/modules.py` | blocks: `SpectrogramNorm`, rotation-invariant MLP, `TDSConvEncoder`, `RNNEncoder`, `TransformerEncoder` (chunked on long inputs), `TemporalConvDownsample` |
| `emg2qwerty/transforms.py` | log-spectrogram + augmentations |
| `config/model/*.yaml` | one file per model |

Pipeline: 2 kHz EMG, 4 s windows → log-spectrogram (125 Hz frames) → model → per-frame char/blank log-probs → CTC loss → greedy or beam+LM decoding → CER.
**If your model downsamples in time**, override `emission_lengths()` in the LightningModule (see `RNNCTCModule`) so CTC gets correct output lengths.

## Team rules

- `main` must always run; develop on a branch, merge when it works.
- Fair comparisons: seed 1501, 40 epochs, same splits; change one thing at a time; select on val, report test.
- Never commit data / checkpoints / logs. **Log every finished run as a row in `results.csv`** (with commit hash).

## Citation

```
@misc{sivakumar2024emg2qwerty,
  title={emg2qwerty: A Large Dataset with Baselines for Touch Typing using Surface Electromyography},
  author={Sivakumar, Viswanath and Seely, Jeffrey and Du, Alan and Bittner, Sean R and Berenzweig, Adam and Bolarinwa, Anuoluwapo and Gramfort, Alexandre and Mandel, Michael I},
  year={2024}, eprint={2410.20081}, archivePrefix={arXiv}, primaryClass={cs.LG}
}
```
