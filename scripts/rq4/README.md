# RQ4 — sampling rate (branch `exp/sampling-rate`)

How much input bandwidth does the anchor need? The raw 2 kHz EMG is resampled to 1000 / 500 / 250 Hz
(anti-aliased: `torchaudio.functional.resample` low-passes at the new Nyquist), everything else is the anchor
(tag `anchor`: CNN+biLSTM stride 4 + grad clipping, 40 epochs, seed 1501, val 14.53 / test 15.69).

| fs (Hz) | Nyquist | `n_fft` | `hop_length` | freq bins | `module.in_features` | `freq_mask_param` | config |
|---|---|---|---|---|---|---|---|
| 2000 (anchor) | 1000 | 64 | 16 | 33 | 528 | 4 | `log_spectrogram` (default) |
| 1000 | 500 | 32 | 8 | 17 | 272 | 2 | `log_spectrogram_fs1000` |
| 500 | 250 | 16 | 4 | 9 | 144 | 1 | `log_spectrogram_fs500` |
| 250 | 125 | 8 | 2 | 5 | 80 | 1 | `log_spectrogram_fs250` |

Fixed: 125 Hz spectrogram frames and 32 ms STFT windows at every rate (`hop = fs/125`, `n_fft = 64·fs/2000`), so
the conv front end, LSTM, CTC lengths, windows/padding (cut in 2 kHz samples before the transforms) and SpecAugment
time masks are identical to the anchor. Resampling sits after temporal jitter (defined in 2 kHz samples) and
before the log-spectrogram, in train, val and test.

Files (all new; nothing existing is modified): `emg2qwerty/resample.py`, `config/transforms/log_spectrogram_fs*.yaml`,
`scripts/rq4/run_rq4.sh`, `results/sampling-rate.csv`.

## Running (1× L4)

```bash
# laptop (gcloud logged in, project set): VM in a US zone, 8 vCPU / 32 GB RAM for 4 parallel runs
GPUS="nvidia-l4:g2-standard-8" VM_NAME=rq4-vm ZONE_PREFIX=us- bash scripts/gcp/find_gpu_vm.sh
gcloud config set compute/zone <ZONE>
gcloud compute scp <data zip> rq4-vm:~/        # ~hours from home; set up the VM meanwhile

# VM (gcloud compute ssh rq4-vm)
git clone https://github.com/rhine-yangrui/emg2qwerty-c247 ~/emg2qwerty && cd ~/emg2qwerty
git checkout exp/sampling-rate && bash scripts/gcp/setup_vm.sh
unzip -j ~/89335547.zip -d data && ls data/*.hdf5 | wc -l   # -j: the zip holds 89335547/*.hdf5; must be 18, directly in data/

bash scripts/rq4/run_rq4.sh smoke                                                             # ~10 min
STOP_WHEN_DONE=1 bash scripts/rq4/run_rq4.sh run fs2000_s1501 fs1000_s1501 fs500_s1501 fs250_s1501  # batch 1
bash scripts/rq4/run_rq4.sh summary
# batch 2: seeds 1502/1503 at the two key points of the curve; then beam+LM at the endpoints:
bash scripts/rq4/run_rq4.sh lm fs2000_s1501 fs250_s1501
```

`fs2000_s1501` reruns the anchor on this VM: environment check and same-hardware reference point.
Log every finished run as a row of `results/sampling-rate.csv` (same columns as `results.csv`).
