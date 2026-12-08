# RQ4: sampling rate

Configs and scripts for training the anchor on EMG resampled to 1000, 500 and 250 Hz. The results are in the
[main README](../../README.md), section RQ4.

`emg2qwerty/resample.py` low-pass filters the signal at the new Nyquist frequency and then downsamples it. This happens
after the temporal jitter and before the log-spectrogram. The STFT window and hop scale with the sampling rate:

| fs (Hz) | `n_fft` | `hop_length` | freq bins | `module.in_features` | `transforms` |
|---|---|---|---|---|---|
| 2000 | 64 | 16 | 33 | 528 | `log_spectrogram` |
| 1000 | 32 | 8 | 17 | 272 | `log_spectrogram_fs1000` |
| 500 | 16 | 4 | 9 | 144 | `log_spectrogram_fs500` |
| 250 | 8 | 2 | 5 | 80 | `log_spectrogram_fs250` |

## Reproducing the runs

Set up a VM with one L4 GPU using `scripts/gcp/` and unpack the 18 session files directly into `data/`
(`unzip -j 89335547.zip -d data`). Six runs fit on the GPU at once and take about 1.5 hours.

```bash
bash scripts/rq4/run_rq4.sh smoke                                        # quick check of all four rates
bash scripts/rq4/run_rq4.sh run fs{2000,1000}_s{1501,1502,1503}_nofm     # _nofm: no frequency masking
bash scripts/rq4/run_rq4.sh run fs{500,250}_s{1501,1502,1503}            # after the first six have finished
bash scripts/rq4/run_rq4.sh run fs{2000,1000}_s{1501,1502,1503}          # default frequency masking
bash scripts/rq4/run_rq4.sh lm fs{2000,1000}_s{1501,1502,1503}_nofm fs{500,250}_s{1501,1502,1503} fs2000_s1501
python scripts/rq4/analyze_rq4.py                                        # error types and EMG spectrum
python scripts/rq4/plot_rq4.py                                           # tables and figure, also runs without a GPU
```

Every run is a row in `results/sampling-rate.csv`.
