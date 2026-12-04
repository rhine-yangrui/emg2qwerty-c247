# RQ4: sampling rate

How high does the EMG sampling rate need to be? We resample the raw 2 kHz recordings to 1000, 500 and 250 Hz and train
the anchor model (git tag `anchor`: CNN + biLSTM, stride 4, gradient clipping, 40 epochs) at each rate, with seeds 1501,
1502 and 1503.

## Setup

The signal is low-pass filtered at the new Nyquist frequency before downsampling to avoid aliasing
(`emg2qwerty/resample.py`). The STFT window and hop are scaled with the sampling rate, so every model sees 32 ms windows
and 125 frames per second. Only the number of frequency bins changes, and with it the input size of the first layer.

| fs (Hz) | Nyquist (Hz) | `n_fft` | `hop_length` | freq bins | `module.in_features` | `transforms` |
|---|---|---|---|---|---|---|
| 2000 | 1000 | 64 | 16 | 33 | 528 | `log_spectrogram` |
| 1000 | 500 | 32 | 8 | 17 | 272 | `log_spectrogram_fs1000` |
| 500 | 250 | 16 | 4 | 9 | 144 | `log_spectrogram_fs500` |
| 250 | 125 | 8 | 2 | 5 | 80 | `log_spectrogram_fs250` |

The rates are compared without SpecAugment frequency masking. The mask width scales with the number of bins and always
rounds down to zero at 500 and 250 Hz, so masking would only affect the two higher rates. Time masking is the same for
all runs.

## Results

Character error rate (CER, %), mean ± standard deviation over the three seeds. The beam + LM column uses the 6-gram
language model with the anchor's decoding parameters (2, 2) and seed 1501 only.

| fs (Hz) | val greedy | test greedy | test beam + LM | params (M) | MFLOPs / s |
|---|---|---|---|---|---|
| 2000 | 13.98 ± 0.31 | 15.39 ± 0.21 | 8.67 | 6.92 | 710 |
| 1000 | 13.52 ± 0.29 | 14.64 ± 0.72 | – | 6.72 | 562 |
| 500 | 13.81 ± 0.46 | 14.89 ± 0.30 | – | 6.62 | 488 |
| 250 | 16.88 ± 0.53 | 16.54 ± 0.33 | 9.40 | 6.57 | 452 |

![CER against sampling rate](../../results/sampling-rate.png)

Lowering the rate to 500 Hz does not hurt accuracy. The 1000 and 500 Hz models have a slightly lower test CER than the
2000 Hz model, but the average gap is below one point and even smaller on the validation session, so we consider the
three rates comparable. The 500 Hz model also needs about 30 % less computation.

At 250 Hz the error rises for every seed, on average by 1.2 points on test and 2.9 points on validation. The language
model narrows the gap to 2000 Hz from 1.3 to 0.7 points on seed 1501 but does not close it.

The other research questions use the anchor with its default frequency masking. These are the matching numbers:

| fs (Hz) | val greedy | test greedy | test beam + LM |
|---|---|---|---|
| 2000 (anchor) | 14.64 ± 0.46 | 15.53 ± 0.16 | 8.11 |
| 1000 | 13.34 ± 0.18 | 14.42 ± 0.48 | – |

## Reproducing the runs

Set up a VM with one L4 GPU using `scripts/gcp/` and unpack the 18 session files directly into `data/`
(`unzip -j 89335547.zip -d data`). Six runs fit on the GPU at once and take about 1.5 hours.

```bash
bash scripts/rq4/run_rq4.sh smoke                                             # quick check of all four rates
bash scripts/rq4/run_rq4.sh run fs{2000,1000}_s{1501,1502,1503}_nofm          # _nofm: no frequency masking
bash scripts/rq4/run_rq4.sh run fs{500,250}_s{1501,1502,1503}                 # after the first six have finished
bash scripts/rq4/run_rq4.sh run fs{2000,1000}_s{1501,1502,1503}               # default frequency masking
bash scripts/rq4/run_rq4.sh lm fs2000_s1501_nofm fs250_s1501 fs2000_s1501     # beam search + LM
bash scripts/rq4/run_rq4.sh summary
```

Every run is a row in `results/sampling-rate.csv`. `python scripts/rq4/plot_rq4.py` prints the tables above and draws
the figure.
