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

### GCP VM — full walkthrough (own project + own $50 coupon)

Everything after step 1 is done from your laptop terminal; no web console needed.

**1. Coupon + project (web, once)**
- Redeem the $50 coupon (link on Bruin Learn) with your UCLA Google account.
- Console → New project → billing account **"Billing Account for Education"**.
  ⚠️ Not "My Billing Account" (the $300 Free Trial): trial accounts **cannot use GPUs** unless upgraded, and once upgraded they charge your card after the credit.
- Enable the Compute Engine API (Console → APIs & Services, or `gcloud services enable compute.googleapis.com`).
- GPU quota: `GPUS_ALL_REGIONS` must be ≥ 1. For education projects it was auto-raised to 1 the first time we created a GPU VM; if creation fails with a quota error, request 1 in IAM & Admin → Quotas.

**2. gcloud on your laptop (once)**
```bash
brew install --cask gcloud-cli
echo 'export PATH=/opt/homebrew/share/google-cloud-sdk/bin:$PATH' >> ~/.zshrc && source ~/.zshrc
gcloud auth login                       # browser login with UCLA account
gcloud config set project <PROJECT_ID>
```

**3. Create the VM** (Deep Learning VM image w/ CUDA driver, 100 GB disk)
```bash
bash scripts/gcp/find_gpu_vm.sh            # VM_NAME=nndl-vm by default
gcloud config set compute/zone <ZONE printed by the script>
```
GPUs are often `ZONE_RESOURCE_POOL_EXHAUSTED` (Monday daytime: every T4 zone worldwide was full). The script probes every zone with a tiny throwaway VM (~15 s/zone), and when it gets a GPU it **holds the slot** while building the real disk, then swaps — tries T4 (n1-standard-4, ≈$0.54/h) first, then L4 (g2-standard-4, ≈$0.85/h, ~2× faster, 23 GB). `GPUS=`, `ZONE_PREFIX=us-`, `ROUNDS=` to customize. (`create_vm.sh` is the older, simpler T4-only version.)
Do this only once — afterwards stop/start the same VM.

**3b. If `instances start` fails with `ZONE_RESOURCE_POOL_EXHAUSTED`**
A stopped VM gives its GPU back; restarting needs free capacity *in that zone*. Instead of waiting, move the VM (env + data + checkpoints) to another zone:
```bash
gcloud compute snapshots create my-snap --source-disk <VM> --source-disk-zone <OLD_ZONE>   # ~5 min, ≈$0.05/GB-month
SNAPSHOT=my-snap VM_NAME=nndl-vm2 bash scripts/gcp/find_gpu_vm.sh
# after checking the new VM works: delete the old VM and the snapshot
```
Also: gcloud logins from the UCLA account expire periodically → `gcloud auth login` again if commands fail with "Reauthentication failed".

**4. Code + environment on the VM**
```bash
gcloud compute ssh nndl-final-project-vm          # first time generates an SSH key; `exit` to leave
# on the VM:
sudo apt-get install -y gh && gh auth login       # private repo access
gh repo clone rhine-yangrui/emg2qwerty-c247 ~/emg2qwerty && cd ~/emg2qwerty
bash scripts/gcp/setup_vm.sh                      # venv + deps + kenlm + sanity check (~10 min)
```

**5. Data** (4.7 GB zip, not in git)
- Preferred: get it straight onto the VM. A teammate who already has it can copy VM→VM; otherwise:
- From laptop: `gcloud compute scp 89335547.zip nndl-final-project-vm:~/` — ⚠️ slow (home upload ~0.3 MB/s ≈ 4 h); keep the laptop awake (`caffeinate -i`).
  Box zip links captured from the browser are single-use, so `wget` on the VM doesn't work with them.
- On the VM: `unzip -q ~/89335547.zip -d /tmp/d && mv /tmp/d/89335547 ~/emg2qwerty/data && rm -rf /tmp/d ~/89335547.zip` → `ls data | wc -l` should be 18.

**6. Daily use**
```bash
gcloud compute instances start nndl-final-project-vm
gcloud compute ssh nndl-final-project-vm          # run long jobs inside tmux so they survive disconnects
gcloud compute instances stop  nndl-final-project-vm   # ALWAYS when done
```
- Cost ≈ **$0.54/h** (T4) or **$0.85/h** (L4) while running; a stopped VM only pays for disk (~$10/month). Set a budget alert in Billing → Budgets.
- VS Code / Cursor: `gcloud compute config-ssh`, then Remote-SSH to the VM (re-run after each start; the external IP changes).

**7. Sharing / switching billing** (later, if needed)
- Add a teammate to a project: IAM → Grant access → their UCLA email, role Editor (Owner if they will switch billing).
- When one coupon runs out, the project can be moved to another member's education billing account (Billing → Account management → My projects → Change billing) — VM, disk and data stay.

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
